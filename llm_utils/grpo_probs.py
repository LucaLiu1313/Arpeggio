import torch
import torch.nn.functional as F

def build_response_mask_from_prompt_lens(prompt_lens: torch.Tensor, T: int, device=None):
    """
    prompt_lens: (B,)
    return: response_mask (B, T) where t >= prompt_len -> True
    """
    if device is None:
        device = prompt_lens.device
    B = prompt_lens.shape[0]
    range_tensor = torch.arange(T, device=device).expand(B, T)
    return range_tensor >= prompt_lens.unsqueeze(1)

def get_prompt_length_from_response_mask(response_mask: torch.Tensor) -> torch.Tensor:
    """
    response_mask: (B, T) or (B, T, P), responseTrue
    return: (B,) prompt length = first index of response
    """
    if response_mask.dim() == 3:
        mask_2d = response_mask.any(dim=-1)
    elif response_mask.dim() == 2:
        mask_2d = response_mask
    else:
        raise ValueError(f"Invalid response_mask dim={response_mask.dim()}")

    if not mask_2d.any():
        raise ValueError("response_mask is all zeros; cannot infer prompt length.")

    return torch.argmax(mask_2d.long(), dim=1)

def sequence_logprob(
    logits: torch.Tensor,
    labels: torch.Tensor,
    response_mask: torch.Tensor,
    pad_mask: torch.Tensor,
):
    """
     (B,T,V)  (B,T,K,V) logits labels (B,T) / (B,T,K)

    logits: (B, T, V) or (B, T, K, V)
    labels: (B, T) or (B, T, K)
    response_mask: (B, T)
    pad_mask: (B, T)
    return: (B,)  logprobresponse
    """
    device = logits.device
    labels = labels.to(device)
    response_mask = response_mask.to(device)
    pad_mask = pad_mask.to(device)

    log_probs = F.log_softmax(logits, dim=-1)

    # gather -> (B,T) or (B,T,K)
    token_log_probs = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)

    # final_mask -> (B,T)
    final_mask = (response_mask & pad_mask)

    # expand mask to match token_log_probs dims, e.g. (B,T) -> (B,T,1)
    while final_mask.dim() < token_log_probs.dim():
        final_mask = final_mask.unsqueeze(-1)

    masked = token_log_probs * final_mask

    # sum over all dims except batch
    return masked.sum(dim=list(range(1, masked.dim())))


import torch
import torch.nn.functional as F

def token_logprob_from_logits(logits, labels):
    """
    logits: (B,T,V) or (B,T,K,V)
    labels: (B,T) or (B,T,K)
    return: (B,T) or (B,T,K)   target token logprob
    """
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)