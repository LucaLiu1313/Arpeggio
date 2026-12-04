''' Multi-scale audio language model using LLAMA3_2 as the backbone
Code based on:
https://github.com/pytorch/torchtune/tree/main
https://github.com/SesameAILabs/csm

The key features:
(1) It is a causal model for both global and local transformer. So it can easily combine with any LLM
(2) We donot calculate the loss for text token, only focusing on audio tokens.
for text sequence, the audio place is set as 0.
for audio sequence, the text place is set as 0.
We use mask token to solve the influence caused by these tokens
'''
from dataclasses import dataclass
import torch
import torch.nn as nn
import torchtune
from huggingface_hub import PyTorchModelHubMixin
from torchtune.models import llama3_2
from typing import List, Tuple
from torch.nn import functional as F

def select_with_fixed_mask(x: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    """
    Args:
        x: (B, T) 
        mask: (B, T) k1
        k: 
    Returns:
        (B, k) 
    """
    indices = torch.nonzero(mask, as_tuple=True)[1].reshape(-1, k)
    return x.gather(1, indices)


def CrossEntropyAndAccuracy_zero(logits, y, mask, ignore_id=0):
    ''' 
    The zero layer loss.
    logits: [B, T, K]
    y: (B, T), mask (B, T)
    '''
    y, mask = y.to(logits.device), mask.to(logits.device)
    #print('ignore_id ', ignore_id, y, logits.shape, mask, mask.shape)
    # assert 1==2
    loss = F.cross_entropy(logits.transpose(1, 2).contiguous(), y.contiguous(), ignore_index=ignore_id, reduction='none')
    
    #assert 1==2
    pred = logits.argmax(2)
    num_all_tokens = mask.int().sum()
    acc = torch.logical_and(pred.eq(y), mask).int().sum() / num_all_tokens
    loss = (loss*mask).sum() / num_all_tokens
    metrics = {'acc_0': acc, 'loss_0': loss.clone().detach()}
    return loss, metrics

def CrossEntropyAndAccuracy_residual(logits, y, loss_weights=[1, 1, 1], ignore_id=None):
    """
       The residual layer loss. 
       mask: (B, T, N)
       logits: (B, T, N, k)
       reserved_mask: (B, T)
       y: (B, T, N)
    """
    y = y.to(logits.device)
    loss_dict = {}
    acc = {}
    loss_avg = 0
    for idx, w in enumerate(loss_weights):

        tmp_logit = logits[:,idx,:].contiguous()

        tmp_y = y[:,idx].contiguous()
        tmp_loss = F.cross_entropy(tmp_logit, tmp_y, ignore_index=ignore_id, reduction='none')
        
        tmp_pred = tmp_logit.argmax(1) # 
        tmp_num_all_tokens = tmp_y.shape[0] # we only calculate the non-mask part
    
        tmp_acc_tk = tmp_pred.eq(tmp_y).int().sum()
        acc[f'acc_{idx+1}'] = tmp_acc_tk/tmp_num_all_tokens
        tmp_loss = tmp_loss.sum()/tmp_num_all_tokens
        loss_avg += tmp_loss*loss_weights[idx]
        loss_dict[f'loss_{idx+1}'] = tmp_loss.clone().detach()
        
    loss_avg = loss_avg/len(loss_weights)
    metrics = {}
    metrics.update(acc)
    metrics.update(loss_dict)
    return loss_avg, metrics

def llama3_2_1B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=16,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=2048,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_1_5B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=24,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=2048,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_2B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=2048,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_3B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=28,
        num_heads=24,
        num_kv_heads=8,
        embed_dim=3072,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_100M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
        embed_dim=1024,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_200M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=8,
        num_heads=8,
        num_kv_heads=2,
        embed_dim=1024,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_300M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=3,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


def llama3_2_7B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=4096,
        max_seq_len=8192,
        intermediate_dim=14336,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )

def llama3_2_400M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    ) 


FLAVORS = {
    "llama-1B": llama3_2_1B,
    "llama-3B": llama3_2_3B,
    "llama-300M": llama3_2_300M,
    "llama-1.5B": llama3_2_1_5B,
    "llama-100M": llama3_2_100M,
    "llama-2B": llama3_2_2B,
    "llama-200M": llama3_2_200M,
    "llama-7B": llama3_2_7B, #modified
    "llama-400M": llama3_2_400M,
}


def _prepare_transformer(model):
    embed_dim = model.tok_embeddings.embedding_dim
    model.tok_embeddings = nn.Identity()
    model.output = nn.Identity()
    return model, embed_dim


def _create_causal_mask(seq_len: int, device: torch.device):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))

def _create_causal_mask_train(seq_len: int, device: torch.device):
    return torch.tril(torch.ones(1, seq_len, seq_len, dtype=torch.bool, device=device))

def _index_causal_mask(mask: torch.Tensor, input_pos: torch.Tensor):
    """ get the expected causal mask based on the position input
    Args:
        mask: (max_seq_len, max_seq_len)
        input_pos: (batch_size, seq_len)

    Returns:
        (batch_size, seq_len, max_seq_len)
    """
    r = mask[input_pos, :]
    return r


def _multinomial_sample_one_no_sync(probs):  # Does multinomial sampling without a cuda synchronization
    q = torch.empty_like(probs).exponential_(1)
    return torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)

def sample_topk(logits: torch.Tensor, topk: int, temperature: float):
    logits = logits / temperature

    filter_value: float = -float("Inf")
    indices_to_remove = logits < torch.topk(logits, topk)[0][..., -1, None]
    scores_processed = logits.masked_fill(indices_to_remove, filter_value)
    scores_processed = torch.nn.functional.log_softmax(scores_processed, dim=-1)
    probs = torch.nn.functional.softmax(scores_processed, dim=-1)

    sample_token = _multinomial_sample_one_no_sync(probs)
    return sample_token


@dataclass
class ModelArgs:
    backbone_flavor: str
    decoder_flavor: str
    text_vocab_size: int
    audio_vocab_size: int
    audio_num_codebooks: int
    cfg_dropout_prob: float


class Model(
    nn.Module,
    PyTorchModelHubMixin,
    pipeline_tag="text-to-song",
):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.backbone, backbone_dim = _prepare_transformer(FLAVORS[config.backbone_flavor]())
        self.decoder, decoder_dim = _prepare_transformer(FLAVORS[config.decoder_flavor]())

        self.text_embeddings = nn.Embedding(config.text_vocab_size, backbone_dim)
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size * config.audio_num_codebooks, backbone_dim)
        self.unconditional_text_embedding = nn.Embedding(1, backbone_dim)
        # +++ CFG END +++

        self.projection = nn.Linear(backbone_dim, decoder_dim, bias=False)
        self.codebook0_head = nn.Linear(backbone_dim, config.audio_vocab_size, bias=False)
        # ✅ FIX Bug #12: Remove hardcoded decoder_dim, use the one from decoder initialization
        # ✅ FIX Bug #9: Remove duplicate audio_head definition
        self.audio_head = nn.Parameter(torch.empty(config.audio_num_codebooks - 1, decoder_dim, config.audio_vocab_size))
        nn.init.xavier_uniform_(self.audio_head)
        # self.muq_linear = nn.Linear(1024, backbone_dim)
        self.muq_linear = nn.Linear(512, backbone_dim)
        self.random_type = 'no_drop' # 'k_style' or 'batch_style'
        
    def sequence_randomly_drop_based_batch(self, x: torch.Tensor, reserved_part=2) -> Tuple[torch.Tensor, torch.Tensor]:
        """
         x  1/B 
        args:
            x (torch.Tensor): (B, T, audio_num_codebooks, D) B  batch sizeT 
            selected_frames (torch.Tensor):  (B, T_subset, 32, D) T_subset = T // B
            mask (torch.Tensor):  (B, T)1 0 
        """
        B, T, _, D = x.shape
        T_subset = T // reserved_part
        mask = torch.zeros(B, T, dtype=x.dtype, device=x.device)
        selected_frames = []
        for i in range(B):
            indices = torch.randperm(T)[:T_subset]
            selected_frames.append(x[i, indices])
            mask[i, indices] = 1
        selected_frames = torch.stack(selected_frames, dim=0)
        return selected_frames, mask

    # def forward_0904(self, tokens: torch.Tensor, labels: torch.Tensor, tokens_mask: torch.Tensor, continuous_segments, starts, input_pos=None):
    #     '''
    #     Args:
    #         tokens: (batch_size, seq_len, audio_num_codebooks+1)
    #         tokens_mask: (batch_size, seq_len, audio_num_codebooks+1)
    #         input_pos: (batch_size, seq_len) positions for each token
    #         mask: (batch_size, seq_len, max_seq_len
    #         continuous_segments: the continuous embedding for style prompt
    #     '''
    #     dtype = next(self.parameters()).dtype
    #     b, s, _ = tokens.size()

    #     uncond_mask = None
    #     if self.training and self.config.cfg_dropout_prob > 0:
    #         prob_mask = torch.rand(b, device=tokens.device) # Shape: (b,)
    #         uncond_mask = (prob_mask < self.config.cfg_dropout_prob)

    #     vocab_size = self.text_embeddings.weight.shape[0] 
        
    #     max_token_val = tokens.max()
    #     min_token_val = tokens.min()

    #     if max_token_val >= vocab_size or min_token_val < 0:
    #         print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    #         print(f"!!! FATAL ERROR: TOKEN ID OUT OF BOUNDS FOUND !!!")
    #         print(f"!!! Vocab Size: {vocab_size}")
    #         print(f"!!! Max Token ID in batch: {max_token_val}")
    #         print(f"!!! Min Token ID in batch: {min_token_val}")
    #         print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            
    #         offending_indices = (tokens >= vocab_size) | (tokens < 0)
    #         print(f"Offending values: {tokens[offending_indices]}")
            
    #         raise IndexError(f"Token ID {max_token_val} is out of bounds for vocab size {vocab_size}")

    #     embeds = self._embed_tokens(tokens, uncond_mask=uncond_mask)
    #     # +++ CFG END +++

    #     masked_embeds = embeds * tokens_mask[:,:-1,:].unsqueeze(-1) # 
    #     h = masked_embeds.sum(dim=2) # merge
        
    #     ####   maping the muq embedding, and then we replace the first embedding as muq  ####
    #     ####   maping the muq embedding, and then we replace the first embedding as muq  ####
    #     continuous_segments = self.muq_linear(continuous_segments.to(h.dtype)) # B, 1, D
    #     if uncond_mask is not None:
    #         uncond_embed = self.unconditional_text_embedding(
    #             torch.zeros(1, device=tokens.device, dtype=torch.long)
    #         )  # Shape: (1, D)
    #         mask_expanded = uncond_mask.view(b, 1).expand_as(continuous_segments)
    #         continuous_segments = torch.where(
    #             mask_expanded,
    #             uncond_embed,
    #             continuous_segments
    #         )
    #     # +++ CFG END +++

    #     # Old-Version of replacing the first embedding as muq
    #     # h[:,0,:] = continuous_segments # replace the first embedding with muq
        
    #     # New-Version of replacing the embedding after tag-embedding as muq
    #     batch_indices = torch.arange(h.shape[0], device=h.device)
    #     h[batch_indices, starts] = continuous_segments.to(h.dtype)

    #     if input_pos is None:
    #         # Training mode - full sequence processing
    #         seq_len = h.size(1)
    #         curr_backbone_mask = _create_causal_mask_train(seq_len, h.device)
    #         g_input_pos = torch.arange(0, seq_len).unsqueeze(0).expand(b, seq_len).long().to(h.device)
    #     else:
    #         # Inference mode with caching
    #         curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)
        
    #     h = self.backbone(h, input_pos=g_input_pos, mask=curr_backbone_mask)

    #         if torch.isnan(h).any() or torch.isinf(h).any():
    #             rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    #             print(f"\n\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    #             print(f"!!! [RANK {rank}] CRITICAL: NaN/Inf detected in self.backbone output 'h' !!!")
    #             print(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
                
                
    #             def _debug_tensor(tensor, name="tensor"):
    #                 if rank != 0: return
    #                 print(f"--- DEBUG: {name} ---")
    #                 stats_tensor = tensor.detach().float()
    #                 print(f"    Shape: {stats_tensor.shape}")
    #                 has_nan = torch.isnan(stats_tensor).any().item()
    #                 has_inf = torch.isinf(stats_tensor).any().item()
    #                 print(f"    Contains NaN: {has_nan}")
    #                 print(f"    Contains Inf: {has_inf}")
    #                 if not has_nan and not has_inf and stats_tensor.numel() > 0:
    #                     print(f"    Min: {stats_tensor.min().item():.6f}")
    #                     print(f"    Max: {stats_tensor.max().item():.6f}")
    #                     print(f"    Mean: {stats_tensor.mean().item():.6f}")
    #                 print("-" * (len(name) + 14))
    #             # ----------------------------------------
    #             _debuf.codebook0_head(h) # 

    #     audio_local_embed = self._embed_local_audio(labels[:,:,:-1]) # remove the text streaming and the last audio streaming
        
    #     #####    forward local    #######
    #     curr_h = torch.cat([h.unsqueeze(2), audio_local_embed], dim=2) # B, seq_len, audio_num_codebooks, D

    #     curr_h = curr_h[tokens_mask[:,1:,0].bool()] # transfer to (N, audio_num_codebooks, D)
       
    #     choosed_label = labels[tokens_mask[:,1:,0].bool()]
    #     # choosed_label = labels
    #     # randomly dropout some frames during training
    #     if self.random_type == 'k_style':
    #         indices = torch.randperm(curr_h.shape[0])[: curr_h.shape[0] // 2]
    #         choosed_label = choosed_label[indices] 
    #         curr_h = curr_h[indices]  # [audio_len//16, embed_dim]
    #     elif self.random_type == 'batch_style':
    #         # not implement now
    #         assert 1==2
    #     else:
    #         # do not dropout
    #         pass
    #     if input_pos is None:
    #         # Training mode - full sequence processing
    #         seq_len = curr_h.size(1)
    #         curr_decoder_mask = _create_causal_mask_train(seq_len, curr_h.device)
    #         curr_pos = torch.arange(0, seq_len).unsqueeze(0).expand(curr_h.shape[0], seq_len).long().to(curr_h.device)
    #     else:
    #         # Inference mode with caching
    #         curr_pos = torch.arange(0, curr_h.size(1), device=curr_h.device).unsqueeze(0)
    #         curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
    #     decoder_h = self.decoder(self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask) # B, 32, D
    #     ci_logits = torch.einsum("bsd,sdv->bsv", decoder_h[:, 1:, :], self.audio_head)
    #     return c0_logits, ci_logits, choosed_label[:,1:]


    def forward(self, tokens: torch.Tensor, labels: torch.Tensor, tokens_mask: torch.Tensor, continuous_segments, starts, input_pos=None):
        '''
        Args:
            tokens: (batch_size, seq_len, audio_num_codebooks+1)
            tokens_mask: (batch_size, seq_len, audio_num_codebooks+1)
            input_pos: (batch_size, seq_len) positions for each token
            mask: (batch_size, seq_len, max_seq_len)
            continuous_segments: the continuous embedding for style prompt
        '''
        dtype = next(self.parameters()).dtype
        b, s, _ = tokens.size()

        uncond_mask = None
        if self.training and self.config.cfg_dropout_prob > 0:
            prob_mask = torch.rand(b, device=tokens.device) # Shape: (b,)
            uncond_mask = (prob_mask < self.config.cfg_dropout_prob)

        vocab_size = self.text_embeddings.weight.shape[0] 
        
        max_token_val = tokens.max()
        min_token_val = tokens.min()


        embeds = self._embed_tokens(tokens, uncond_mask=uncond_mask)
        # +++ CFG END +++

        masked_embeds = embeds * tokens_mask[:,:-1,:].unsqueeze(-1) # 
        h = masked_embeds.sum(dim=2) # merge
        
        ####   maping the muq embedding, and then we replace the first embedding as muq  ####
        ####   maping the muq embedding, and then we replace the first embedding as muq  ####
        continuous_segments = self.muq_linear(continuous_segments.to(h.dtype)) # B, 1, D
        if uncond_mask is not None:
            uncond_embed = self.unconditional_text_embedding(
                torch.zeros(1, device=tokens.device, dtype=torch.long)
            )  # Shape: (1, D)
            mask_expanded = uncond_mask.view(b, 1).expand_as(continuous_segments)
            continuous_segments = torch.where(
                mask_expanded,
                uncond_embed,
                continuous_segments
            )
        # +++ CFG END +++

        # Old-Version of replacing the first embedding as muq
        # h[:,0,:] = continuous_segments # replace the first embedding with muq
        
        # New-Version of replacing the embedding after tag-embedding as muq
        batch_indices = torch.arange(h.shape[0], device=h.device)
        h[batch_indices, starts] = continuous_segments.to(h.dtype)

        if input_pos is None:
            # Training mode - full sequence processing
            seq_len = h.size(1)
            use_cache = (not getattr(self, "disable_cache", False)) and self.backbone.caches_are_enabled()
            if use_cache:
                g_input_pos = torch.arange(0, seq_len, device=h.device).unsqueeze(0).expand(b, seq_len)
                curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, g_input_pos)
                h = self.backbone(h, input_pos=g_input_pos, mask=curr_backbone_mask)
            else:
                curr_backbone_mask = _create_causal_mask_train(seq_len, h.device)
                h = self.backbone(h, input_pos=None, mask=curr_backbone_mask)
        else:
            # Inference mode with caching
            curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)
            h = self.backbone(h, input_pos=input_pos, mask=curr_backbone_mask)

        c0_logits = self.codebook0_head(h) # 

        audio_local_embed = self._embed_local_audio(labels[:,:,:-1]) # remove the text streaming and the last audio streaming
        
        #####    forward local    #######
        curr_h = torch.cat([h.unsqueeze(2), audio_local_embed], dim=2) # B, seq_len, audio_num_codebooks, D

        # curr_h = curr_h[tokens_mask[:,1:,0].bool()] # transfer to (N, audio_num_codebooks, D)
       
        # choosed_label = labels[tokens_mask[:,1:,0].bool()]
        # choosed_label = labels
        # randomly dropout some frames during training
        if self.random_type == 'k_style':
            indices = torch.randperm(curr_h.shape[0])[: curr_h.shape[0] // 2]
            choosed_label = choosed_label[indices] 
            curr_h = curr_h[indices]  # [audio_len//16, embed_dim]
        elif self.random_type == 'batch_style':
            # not implement now
            assert 1==2
        else:
            # do not dropout
            pass
        if input_pos is None:
            # Training mode - full sequence processing
            seq_len = curr_h.size(2) # seq_len is now the number of codebooks (8)
            curr_decoder_mask = _create_causal_mask_train(seq_len, curr_h.device)
            curr_pos = torch.arange(0, seq_len, device=curr_h.device)
        else:
            # Inference mode logic...
            pass

        b, t, n_codebooks, d = curr_h.shape
        decoder_input = curr_h.view(b * t, n_codebooks, d)
        
        curr_pos = curr_pos.unsqueeze(0).expand(b * t, -1)

        decoder_h = self.decoder(self.projection(decoder_input), input_pos=curr_pos, mask=curr_decoder_mask)
        
        ci_logits_flat = torch.einsum("bsd,sdv->bsv", decoder_h[:, 1:, :], self.audio_head)
        
        # ========================= MODIFICATION START =========================
        _, _, v = ci_logits_flat.shape # get vocab size
        ci_logits = ci_logits_flat.view(b, t, 7, v)
        
        return c0_logits, ci_logits, labels[:, :, 1:]

    def setup_caches(self, max_batch_size: int) -> torch.Tensor:
        """Setup KV caches and return a causal mask."""
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device

        if device.type == 'cuda':
            with torch.cuda.device(device):
                self.backbone.setup_caches(max_batch_size, dtype)
                self.decoder.setup_caches(max_batch_size, dtype, decoder_max_seq_len=self.config.audio_num_codebooks)
        else:
            self.backbone.setup_caches(max_batch_size, dtype)
            self.decoder.setup_caches(max_batch_size, dtype, decoder_max_seq_len=self.config.audio_num_codebooks)

        self.register_buffer("backbone_causal_mask", _create_causal_mask(self.backbone.max_seq_len, device))
        self.register_buffer("decoder_causal_mask", _create_causal_mask(self.config.audio_num_codebooks, device))

    def setup_caches_explicit(self, max_batch_size: int, max_seq_len: int) -> None:
        """
        Explicit cache setup for inference paths that require a concrete max_seq_len.
        This does not change training behavior and is safe to call from AR rollout.
        """
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device
        max_seq_len = int(max_seq_len)

        # Unwrap if FSDP/other wrappers are present
        bb = self.backbone.module if hasattr(self.backbone, "module") else self.backbone
        dec = self.decoder.module if hasattr(self.decoder, "module") else self.decoder

        # Ensure explicit max seq len set (some torchtune versions read attrs as fallback)
        for attr in ("max_seq_len", "encoder_max_seq_len", "decoder_max_seq_len"):
            if hasattr(bb, attr):
                setattr(bb, attr, max_seq_len)

        def _setup_layers(transformer, seq_len: int):
            if hasattr(transformer, "layers"):
                for layer in transformer.layers:
                    if hasattr(layer, "setup_caches"):
                        layer.setup_caches(
                            max_batch_size,
                            dtype,
                            encoder_max_seq_len=seq_len,
                            decoder_max_seq_len=seq_len,
                        )

        if device.type == 'cuda':
            with torch.cuda.device(device):
                _setup_layers(bb, max_seq_len)
                dec_len = self.config.audio_num_codebooks
                for attr in ("max_seq_len", "encoder_max_seq_len", "decoder_max_seq_len"):
                    if hasattr(dec, attr):
                        setattr(dec, attr, dec_len)
                _setup_layers(dec, dec_len)
        else:
            _setup_layers(bb, max_seq_len)
            dec_len = self.config.audio_num_codebooks
            for attr in ("max_seq_len", "encoder_max_seq_len", "decoder_max_seq_len"):
                if hasattr(dec, attr):
                    setattr(dec, attr, dec_len)
            _setup_layers(dec, dec_len)

        self.register_buffer("backbone_causal_mask", _create_causal_mask(max_seq_len, device))
        self.register_buffer("decoder_causal_mask", _create_causal_mask(self.config.audio_num_codebooks, device))

    def generate_frame(
        self,
        tokens: torch.Tensor,
        tokens_mask: torch.Tensor,
        input_pos: torch.Tensor,
        temperature: float,
        topk: int,
        cfg_scale: float = 2.0,
        continuous_segments: torch.Tensor = None,
        starts = None,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (batch_size, seq_len, audio_num_codebooks+1)
            tokens_mask: (batch_size, seq_len, audio_num_codebooks+1)
            input_pos: (batch_size, seq_len) positions for each token
            mask: (batch_size, seq_len, max_seq_len

        Returns:
            (batch_size, audio_num_codebooks) sampled tokens
        """
        dtype = next(self.parameters()).dtype
        b, s, _ = tokens.size()

        use_cache = (not getattr(self, "disable_cache", False)) and hasattr(self.backbone, "caches_are_enabled") and self.backbone.caches_are_enabled()
        if use_cache:
            curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)
        else:
            curr_backbone_mask = _create_causal_mask_train(s, tokens.device)
            input_pos = None

        uncond_mask = None
        if cfg_scale > 1.0 and b > 1:
            actual_B = b // 2
            uncond_mask = torch.cat([
                torch.zeros(actual_B, dtype=torch.bool, device=tokens.device),
                torch.ones(actual_B, dtype=torch.bool, device=tokens.device)
            ])
        
        embeds = self._embed_tokens(tokens, uncond_mask=uncond_mask)
        # +++ CFG END +++

        masked_embeds = embeds * tokens_mask.unsqueeze(-1) # 
        h = masked_embeds.sum(dim=2) # merge
        # print(f"--------- h shape after merge: {h.shape} ---------") 
        if continuous_segments is not None:
            '''during the inference, the continuous_segments only be used in the first inference step'''
            continuous_segments = self.muq_linear(continuous_segments.to(h.dtype)) # B, 1, D
            # print('continuous_segments ', continuous_segments.shape)
            if uncond_mask is not None:
                uncond_embed = self.unconditional_text_embedding(
                            torch.zeros(1, device=tokens.device, dtype=torch.long)
                            )  # Shape: (1, D)
                mask_expanded = uncond_mask.view(b, 1).expand_as(continuous_segments)
                continuous_segments = torch.where(
                    mask_expanded,
                    uncond_embed,
                    continuous_segments
                )
                # print('uncond_embed ', uncond_embed.shape)
                # print('uncond_mask ', uncond_mask.shape)
                # print('continuous_segments 2', continuous_segments.shape)
                # assert 1==2
            #h[:,0,:] = continuous_segments[:,0,:] # replace the first embedding with muq
            # print('starts ', starts.shape, continuous_segments.shape)
            # h[starts] = continuous_segments.to(h.dtype)
            batch_indices = torch.arange(h.shape[0], device=h.device)
            h[batch_indices, starts] = continuous_segments.to(h.dtype)
        _current_device = next(self.parameters()).device
        h = h.to(device=_current_device)
        self.backbone = self.backbone.to(device=_current_device)
        # print(f"--------- h shape before backbone: {h.shape} ---------")
        h = self.backbone(h, input_pos=input_pos, mask=curr_backbone_mask).to(dtype=dtype)
        last_h = h[:, -1, :] # the last frame
        c0_logits = self.codebook0_head(last_h) # only predict the audio part
        # print(f"--------- c0_logits shape before cfg: {c0_logits.shape} ---------")
        if cfg_scale > 1.0 and b > 1:
            logits_c0 = c0_logits[1:,:] + (c0_logits[0:1,:]-c0_logits[1:,:])*cfg_scale
            # print(f"--------- logits_c0 shape after cfg: {logits_c0.shape} ---------")
            c0_sample = sample_topk(logits_c0, topk, temperature)
            # print(f"--------- c0_sample shape after topk: {c0_sample.shape} ---------")
            c0_sample = c0_sample.repeat(2, 1) # repeat to uncondition
            # print(f"--------- c0_sample shape after repeat: {c0_sample.shape} ---------")
            # last_h = last_h[1:].repeat(2, 1)  # align batch dim with c0_sample
        else:
            c0_sample = sample_topk(c0_logits, topk, temperature)
        c0_embed = self._embed_audio(0, c0_sample) # sampling audio

        curr_h = torch.cat([last_h.unsqueeze(1), c0_embed], dim=1)

        curr_sample = c0_sample.clone()
        dbg_once = not hasattr(self, "_dbg_once")
        if dbg_once:
            self._dbg_once = True
            print(
                "[GEN] first frame: c0",
                curr_sample[:, 0].min().item(),
                curr_sample[:, 0].max().item(),
            )
        curr_pos = torch.arange(0, curr_h.size(1), device=curr_h.device).unsqueeze(0).repeat(curr_h.size(0), 1)
        use_dec_cache = (not getattr(self, "disable_cache", False)) and hasattr(self.decoder, "caches_are_enabled") and self.decoder.caches_are_enabled()
        if use_dec_cache:
            # Decoder caches must be reset every frame.
            self.decoder.reset_caches() # !!!!
        self.decoder = self.decoder.to(device=_current_device)
        # print(f">>>>>>>> curr_h shape before decoder: {curr_h.shape} ---------")
        for i in range(1, self.config.audio_num_codebooks):
            if dbg_once and i in [1, 2, 3]:
                print(
                    "[GEN] i",
                    i,
                    "curr_h_len",
                    curr_h.size(1),
                    "curr_pos_len",
                    curr_pos.size(1),
                )
            if use_dec_cache:
                curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
                decoder_h = self.decoder(self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask).to(dtype=dtype)
            else:
                curr_decoder_mask = _create_causal_mask_train(curr_h.size(1), curr_h.device)
                decoder_h = self.decoder(self.projection(curr_h), input_pos=None, mask=curr_decoder_mask).to(dtype=dtype)
            # print(f">>>>>>>> decoder_h shape: {decoder_h.shape} ---------")
            ci_logits = torch.mm(decoder_h[:, -1, :], self.audio_head[i - 1])
            if cfg_scale > 1.0 and b > 1:
                logits_ci = ci_logits[1:,:] + (ci_logits[0:1,:]-ci_logits[1:,:])*cfg_scale
                ci_sample = sample_topk(logits_ci, topk, temperature)
                ci_sample = ci_sample.repeat(2, 1)
            else:
                ci_sample = sample_topk(ci_logits, topk, temperature)
            ci_embed = self._embed_audio(i, ci_sample)
            curr_sample = torch.cat([curr_sample, ci_sample], dim=1)
            if use_dec_cache:
                # cache path: feed only the latest token at the next step
                curr_h = ci_embed
                curr_pos = curr_pos[:, -1:] + 1
            else:
                # no-cache path: keep full context for subsequent codebooks
                curr_h = torch.cat([curr_h, ci_embed], dim=1)
                curr_pos = torch.arange(0, curr_h.size(1), device=curr_h.device).unsqueeze(0).repeat(curr_h.size(0), 1)
        # print(f"    - curr_sample shape: {curr_sample.shape}")

        # 0928-check value
        if isinstance(curr_sample, torch.Tensor):
            sample = curr_sample
            if sample.max() >= 8192:
                sample = torch.clamp(sample, 0, 8191)
            
            curr_sample = sample.to(dtype=torch.long)

        return curr_sample

    def reset_caches(self):
        self.backbone.reset_caches()
        self.decoder.reset_caches()

    def clear_caches(self):
        """Clear KV caches so forward can run in no-cache mode."""
        def _clear_attn(attn):
            if hasattr(attn, "kv_cache"):
                attn.kv_cache = None
            if hasattr(attn, "cache_pos"):
                attn.cache_pos = None
    
        for layer in getattr(self.backbone, "layers", []):
            if hasattr(layer, "attn"):
                _clear_attn(layer.attn)
        for layer in getattr(self.decoder, "layers", []):
            if hasattr(layer, "attn"):
                _clear_attn(layer.attn)

    def _embed_local_audio(self, tokens):
        ''' the token from 0-30
        '''
        audio_tokens = tokens + (self.config.audio_vocab_size * torch.arange(self.config.audio_num_codebooks-1, device=tokens.device))
        audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
            tokens.size(0), tokens.size(1), self.config.audio_num_codebooks-1, -1
        )
        return audio_embeds

    def _embed_audio(self, codebook: int, tokens: torch.Tensor) -> torch.Tensor:
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def _embed_tokens(self, tokens: torch.Tensor, uncond_mask: torch.Tensor | None) -> torch.Tensor:
        """
         token 
         uncond_mask 
        
        Args:
            tokens (torch.Tensor):  token (B, S, L)
            uncond_mask (torch.Tensor, optional):  (B,)
                                                    True
        
        Returns:
            torch.Tensor:  (B, S, L, D)
        """
        B, S, _ = tokens.size()
        # Defensive: under FSDP summon_full_params, the embedding weight may
        # still be a 1-D FlatParameter in some PyTorch versions.  Fall back to
        # manual F.embedding with a reshaped view so it always works.
        _tw = self.text_embeddings.weight
        if _tw.dim() == 1 and _tw.numel() > 0:
            # use_orig_params=False: weight is a 1-D FlatParameter that can be reshaped
            _tw = _tw.view(self.text_embeddings.num_embeddings, self.text_embeddings.embedding_dim)
            text_embeds = F.embedding(tokens[:, :, -1], _tw, padding_idx=self.text_embeddings.padding_idx)
        else:
            # Normal case (2-D weight) or FSDP freed state (numel==0); let the module handle it
            text_embeds = self.text_embeddings(tokens[:, :, -1]) # the last layer is text token

        if uncond_mask is not None:
            uncond_text_embed = self.unconditional_text_embedding(
                torch.zeros(1, device=tokens.device, dtype=torch.long)
            ) # Shape (1, D)

            # uncond_mask shape: (B,) -> (B, 1, 1)
            mask_expanded = uncond_mask.view(B, 1, 1).expand_as(text_embeds)
            
            text_embeds = torch.where(
                mask_expanded,
                uncond_text_embed, # broadcasted to (B, S, D)
                text_embeds
            )
        # +++ CFG END +++

        text_embeds = text_embeds.unsqueeze(-2) 

        audio_tokens = tokens[:, :, :-1] + (
            self.config.audio_vocab_size * torch.arange(self.config.audio_num_codebooks, device=tokens.device)
        )
        _aw = self.audio_embeddings.weight
        if _aw.dim() == 1 and _aw.numel() > 0:
            # use_orig_params=False: weight is a 1-D FlatParameter that can be reshaped
            _aw = _aw.view(self.audio_embeddings.num_embeddings, self.audio_embeddings.embedding_dim)
            audio_embeds = F.embedding(audio_tokens.view(-1), _aw, padding_idx=self.audio_embeddings.padding_idx).reshape(
                tokens.size(0), tokens.size(1), self.config.audio_num_codebooks, -1
            )
        else:
            # Normal case (2-D weight) or FSDP freed state (numel==0); let the module handle it
            audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
                tokens.size(0), tokens.size(1), self.config.audio_num_codebooks, -1
            )
        return torch.cat([audio_embeds, text_embeds], dim=-2)

    def get_fsdp_wrap_module_list(self) -> List[nn.Module]:
        return list(self.backbone.layers)
