import torch
import torch.nn.functional as F

class TFRunner:

    def __init__(
        self,
        model,
        K_audio: int,
        pad_token: int,
        semantic_eos: int,
        text_pad_token: int = 0,
        audio_vocab_size: int | None = None,  
    ):
        self.m = model
        self.K = int(K_audio)
        self.pad = int(pad_token)
        self.eos = int(semantic_eos)
        self.text_pad = int(text_pad_token)
        self.audio_vocab = int(audio_vocab_size) if audio_vocab_size is not None else int(pad_token)
        if self.audio_vocab > self.pad:
            # Keep noise sampling inside base codebook range (exclude PAD/EOS).
            self.audio_vocab = self.pad

    @torch.no_grad()
    def apply_contextual_noise_audio(
        self,
        audio_tokens: torch.Tensor,
        noise_ratio: float,
        group_indices=None,
    ):
        """
        audio_tokens: [B, T, K]
        - corrupt ONLY INPUT side, only on codebook slots in group_indices (all K if None)
        - do not corrupt PAD/EOS
        - random replacement in [0, audio_vocab)
        Returns: (noisy_audio, noise_mask)
          noise_mask: [B, T, K] bool, True where token was replaced
        """
        noise_mask = torch.zeros_like(audio_tokens, dtype=torch.bool)
        if noise_ratio <= 0.0:
            return audio_tokens, noise_mask

        x = audio_tokens.clone()
        device = x.device

        prob = torch.rand_like(x.float()) < float(noise_ratio)
        valid = (x != self.pad) & (x != self.eos)

        if group_indices is not None and len(group_indices) > 0:
            slot_mask = torch.zeros(x.shape[-1], device=device, dtype=torch.bool)
            for idx in group_indices:
                if 0 <= idx < x.shape[-1]:
                    slot_mask[idx] = True
            # broadcast to [B, T, K]
            slot_mask = slot_mask.view(1, 1, -1).expand_as(x)
            mask = prob & valid & slot_mask
        else:
            mask = prob & valid

        rand = torch.randint(
            low=0,
            high=self.audio_vocab,
            size=x.shape,
            device=device,
            dtype=x.dtype,
        )
        x[mask] = rand[mask]
        noise_mask = mask
        return x, noise_mask

    @staticmethod
    def _top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
        """
        logits: [..., V]
        Returns filtered logits (masked to -inf) for sampling.
        """
        V = logits.size(-1)
        top_k = int(max(0, min(int(top_k), V)))

        if top_k > 0:
            values, _ = torch.topk(logits, top_k, dim=-1)
            min_values = values[..., -1, None]
            logits = torch.where(logits < min_values, torch.full_like(logits, float("-inf")), logits)

        if 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

            sorted_remove = cumulative_probs > float(top_p)
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = 0

            remove = sorted_remove.scatter(-1, sorted_indices, sorted_remove)
            logits = logits.masked_fill(remove, float("-inf"))

        return logits

    @staticmethod
    def _gather_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        logits: [..., V]
        labels: [...]
        return: [...]
        """
        logp = F.log_softmax(logits, dim=-1)
        return torch.gather(logp, -1, labels.unsqueeze(-1)).squeeze(-1)

    def forward_parallel_tf(
        self,
        full_tokens: torch.Tensor,          # [B, T, D>=K] (prompt+response; may include extra non-audio slots)
        full_masks: torch.Tensor,           # [B, T, D]
        continuous_segments: torch.Tensor,
        starts: torch.Tensor,
        noise_ratio: float = 0.0,
        noise_group_indices=None,           # which codebook slots to corrupt; None = all K
        labels_override: torch.Tensor | None = None,  # optional [B, T-1, K] for Local Decoder input
        debug: bool = False,
    ):
        """
        Returns dict with:
          - input_tokens:  [B, T-1, D]
          - tokens_mask:   [B, T-1, D]
          - labels_audio:  [B, T-1, K]
          - c0_logits:     [B, T-1, V0]
          - ci_logits:     [B, T-1, Kcb, V] or None
          - label_c0:      [B, T-1]
          - label_ci:      [B, T-1, Kcb] or None
          - masks_audio:   [B, T-1, K]   (PAD excluded)
        """
        assert full_tokens.dim() == 3, f"Expect full_tokens [B,T,D], got {tuple(full_tokens.shape)}"
        assert full_tokens.shape[-1] >= self.K, f"D must >= K={self.K}, got D={full_tokens.shape[-1]}"

        B, T, D = full_tokens.shape
        K = self.K

        # audio part
        audio = full_tokens[:, :, :K]
        audio_mask = full_masks[:, :, :K]

        # non-audio context (text slot etc.)
        extra = full_tokens[:, :, K:] if D > K else None
        extra_mask = full_masks[:, :, K:] if D > K else None

        # input corruption on audio only
        noisy_audio, noise_mask_audio = self.apply_contextual_noise_audio(
            audio, noise_ratio=noise_ratio, group_indices=noise_group_indices
        )

        # rebuild noisy full
        if extra is not None:
            noisy_full = torch.cat([noisy_audio, extra], dim=-1)
            noisy_mask = torch.cat([audio_mask, extra_mask], dim=-1)
        else:
            noisy_full = noisy_audio
            noisy_mask = audio_mask

        # TF shift
        input_tokens = noisy_full[:, :-1, :].contiguous()         # [B, T-1, D]
        tokens_mask = noisy_mask.contiguous()
        labels_audio = full_tokens[:, 1:, :K].contiguous()        # [B, T-1, K] (clean GT targets)
        local_labels = (
            labels_override.contiguous()
            if labels_override is not None
            else noisy_full[:, 1:, :K].contiguous()
        )

        if debug:
            ar = (audio != self.pad).float().mean().item()
            print(f"[TF] B={B} T={T} D={D} K={K} audio_valid_ratio={ar:.3f} noise={noise_ratio}")

        c0_logits, ci_logits, _ = self.m(
            tokens=input_tokens,
            labels=local_labels,
            tokens_mask=tokens_mask,
            continuous_segments=continuous_segments,
            starts=starts,
        )

        label_c0 = labels_audio[:, :, 0]  # [B, T-1]

        if ci_logits is not None and ci_logits.numel() > 0:
            # your pipe uses n_cb = ci_logits.shape[2]
            n_cb = int(ci_logits.shape[2])
            label_ci = labels_audio[:, :, 1:1 + n_cb]  # [B, T-1, n_cb]
        else:
            label_ci = None

        masks_audio = (labels_audio != self.pad).bool()  # [B, T-1, K]

        return {
            "input_tokens": input_tokens,
            "tokens_mask": tokens_mask,
            "labels_audio": labels_audio,
            "c0_logits": c0_logits,
            "ci_logits": ci_logits,
            "label_c0": label_c0,
            "label_ci": label_ci,
            "masks_audio": masks_audio,
            "noisy_full": noisy_full,
            "noisy_mask": noisy_mask,
            # noise_mask_audio: [B, T, K] bool, True where input token was replaced by noise
            # shifted to [B, T-1, K] to align with logits (position t predicts t+1, so
            # the noisy INPUT at position t corresponds to logit at position t predicting label t+1)
            "noise_mask_labels": noise_mask_audio[:, :-1, :].contiguous(),
        }

    @torch.no_grad()
    def sample_from_tf_logits(
        self,
        c0_logits: torch.Tensor,                 # [B, T-1, V0]
        ci_logits: torch.Tensor | None,          # [B, T-1, Kcb, V] or None
        temperature: float = 0.95,
        top_k: int = 0,
        top_p: float = 1.0,
        num_generations: int = 1,                # G
        response_mask: torch.Tensor | None = None,  # [B*G, T-1] or [B, T-1]
        eos_token: int | None = None,
        trim_eos: bool = True,
        return_per_token: bool = True,
        group_indices: list[int] | None = None,
        noisy_full: torch.Tensor | None = None,
        noisy_mask: torch.Tensor | None = None,
        continuous_segments: torch.Tensor | None = None,
        starts: torch.Tensor | None = None,
        debug: bool = False,
    ):
        """
        Returns:
          tokens_audio:        [B*G, T-1, K]  (sampled audio tokens only; no extra/text slot)
          old_logprob_tok:     [B*G, T-1, K]  (if return_per_token else None)
          old_logprob:         [B*G]          (sum over response T-1,K)
        NOTE:
          - sampling distribution includes temperature + topk/topp
          - "old" logprob is computed from that SAME filtered distribution (Janus-style)
        """

        assert c0_logits.dim() == 3, f"c0_logits must be [B,T,V], got {tuple(c0_logits.shape)}"
        B, Tp, V0 = c0_logits.shape
        K = self.K

        # determine ci codebooks count from logits
        if ci_logits is not None and ci_logits.numel() > 0:
            assert ci_logits.dim() == 4, f"ci_logits must be [B,T,Kcb,V], got {tuple(ci_logits.shape)}"
            Kcb = int(ci_logits.shape[2])
            Vc = int(ci_logits.shape[-1])
        else:
            Kcb, Vc = 0, 0

        G = int(num_generations)
        # repeat logits B -> B*G
        c0_rep = c0_logits.repeat_interleave(G, dim=0)  # [B*G, Tp, V0]
        if Kcb > 0:
            ci_rep = ci_logits.repeat_interleave(G, dim=0)  # [B*G, Tp, Kcb, V]
        else:
            ci_rep = None

        # sampling helper
        def _sample_and_lp(logits_btV: torch.Tensor):
            # logits_btV: [N, T, V]
            temp = float(max(temperature, 1e-5))
            logits = logits_btV / temp
            logits = self._top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            probs = torch.softmax(logits, dim=-1)
            idx = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(logits.size(0), logits.size(1))
            lp = self._gather_logprob(logits, idx)  # IMPORTANT: gather logprob from filtered logits
            return idx, lp

        # ---- c0 ----
        c0_ids, c0_lp = _sample_and_lp(c0_rep)  # [B*G,Tp], [B*G,Tp]

        # ---- ci ----
        if Kcb > 0:
            group_ci = sorted([int(k) - 1 for k in (group_indices or []) if int(k) > 0 and (int(k) - 1) < Kcb])
            use_intra_ar = (
                len(group_ci) > 1
                and noisy_full is not None
                and noisy_mask is not None
                and continuous_segments is not None
                and starts is not None
            )
            if use_intra_ar:
                ci_ids = torch.full((B * G, Tp, Kcb), self.pad, device=c0_rep.device, dtype=torch.long)
                ci_lp = torch.zeros((B * G, Tp, Kcb), device=c0_rep.device, dtype=c0_lp.dtype)
                noisy_full_rep = noisy_full.repeat_interleave(G, dim=0)
                noisy_mask_rep = noisy_mask.repeat_interleave(G, dim=0)
                cs_rep = continuous_segments.repeat_interleave(G, dim=0)
                starts_rep = starts.repeat_interleave(G, dim=0)
                cur_local_labels = noisy_full_rep[:, 1:, :K].clone()
                if group_indices is not None and 0 in group_indices:
                    cur_local_labels[:, :, 0] = c0_ids
                for step_idx, k in enumerate(group_ci):
                    if step_idx == 0:
                        logits_k = ci_rep[:, :, k, :]
                    else:
                        ar_out = self.forward_parallel_tf(
                            full_tokens=noisy_full_rep,
                            full_masks=noisy_mask_rep,
                            continuous_segments=cs_rep,
                            starts=starts_rep,
                            noise_ratio=0.0,
                            labels_override=cur_local_labels,
                            debug=False,
                        )
                        logits_k = ar_out["ci_logits"][:, :, k, :]
                    ids_k, lp_k = _sample_and_lp(logits_k)
                    ci_ids[:, :, k] = ids_k
                    ci_lp[:, :, k] = lp_k
                    cur_local_labels[:, :, k + 1] = ids_k
            else:
                ci_ids_list = []
                ci_lp_list = []
                for k in range(Kcb):
                    ids_k, lp_k = _sample_and_lp(ci_rep[:, :, k, :])  # [B*G,Tp]
                    ci_ids_list.append(ids_k.unsqueeze(-1))
                    ci_lp_list.append(lp_k.unsqueeze(-1))
                ci_ids = torch.cat(ci_ids_list, dim=-1)  # [B*G,Tp,Kcb]
                ci_lp = torch.cat(ci_lp_list, dim=-1)    # [B*G,Tp,Kcb]
        else:
            ci_ids = None
            ci_lp = None

        # assemble audio tokens [B*G, Tp, K]
        # convention: slot0=c0, slots1..Kcb=ci, remaining slots (if any) pad
        N = B * G
        tokens_audio = torch.full((N, Tp, K), self.pad, device=c0_rep.device, dtype=torch.long)
        tokens_audio[:, :, 0] = c0_ids
        if Kcb > 0:
            tokens_audio[:, :, 1:1 + Kcb] = ci_ids

        # old token logprobs [B*G, Tp, K]
        old_token_lp = None
        if return_per_token:
            old_token_lp = torch.zeros((N, Tp, K), device=c0_rep.device, dtype=c0_lp.dtype)
            old_token_lp[:, :, 0] = c0_lp
            if Kcb > 0:
                old_token_lp[:, :, 1:1 + Kcb] = ci_lp

        # build response mask in sampling stage (aligns with on-policy logprob)
        if response_mask is None:
            response_mask_used = torch.ones((N, Tp), device=c0_rep.device, dtype=torch.bool)
        else:
            response_mask_used = response_mask.to(device=c0_rep.device, dtype=torch.bool)
            if response_mask_used.dim() == 3 and response_mask_used.size(-1) == 1:
                response_mask_used = response_mask_used.squeeze(-1)
            if response_mask_used.shape[0] == B:
                response_mask_used = response_mask_used.repeat_interleave(G, dim=0)
            if response_mask_used.shape[0] != N or response_mask_used.shape[1] != Tp:
                raise ValueError(
                    f"response_mask shape {tuple(response_mask_used.shape)} must be [B*G, T-1]={N, Tp}"
                )

        if trim_eos and eos_token is not None:
            eos_frame_mask = (tokens_audio[:, :, 0] == int(eos_token))
            has_eos = eos_frame_mask.any(dim=1)
            first_eos = torch.where(
                has_eos,
                eos_frame_mask.long().argmax(dim=1),
                torch.full((N,), Tp, device=c0_rep.device, dtype=torch.long),
            )
            t = torch.arange(Tp, device=c0_rep.device).unsqueeze(0)
            keep = t <= first_eos.unsqueeze(1)
            response_mask_used = response_mask_used & keep

        # seq logprob = sum over (response T,K) excluding PAD ids
        if old_token_lp is None:
            tok_lp_tmp = torch.zeros((N, Tp, K), device=c0_rep.device, dtype=c0_lp.dtype)
            tok_lp_tmp[:, :, 0] = c0_lp
            if Kcb > 0:
                tok_lp_tmp[:, :, 1:1 + Kcb] = ci_lp
            mask = response_mask_used.unsqueeze(-1) & (tokens_audio != self.pad)
            old_seq_lp = (tok_lp_tmp * mask.to(tok_lp_tmp.dtype)).sum(dim=(1, 2))
        else:
            mask = response_mask_used.unsqueeze(-1) & (tokens_audio != self.pad)
            old_seq_lp = (old_token_lp * mask.to(old_token_lp.dtype)).sum(dim=(1, 2))

        if debug:
            pad_ratio = (tokens_audio == self.pad).float().mean().item()
            print(f"[TF-SAMPLE] N={N} Tp={Tp} K={K} Kcb={Kcb} pad_ratio={pad_ratio:.3f} old_seq_lp_mean={old_seq_lp.mean().item():.3f}")

        return {
            "tokens_audio": tokens_audio,               # [B*G, T-1, K]
            "old_logprob": old_seq_lp,                  # [B*G]
            "old_logprob_tok": old_token_lp,            # [B*G, T-1, K] or None
            "response_mask": response_mask_used,        # [B*G, T-1]
            "old_token_logprobs": old_token_lp,         # backward compat
            "old_seq_logprob": old_seq_lp,              # backward compat
        }
