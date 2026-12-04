# Arpeggio

Official implementation of **Arpeggio: Hierarchical Alignment for Autoregressive Audio Generation via Variational Policy Optimization**.

Arpeggio is a lightweight RL post-training framework for RVQ-based autoregressive audio generators. It partitions RVQ codebook layers into ordered subsets by acoustic role, factorizes its variational posterior via perturbed subset-wise teacher forcing with exposure-bias regularization ($\mathcal{L}_{\mathrm{reg}}$), and optimizes subset-isolated waveform acoustic rewards under GRPO—resolving cross-layer gradient conflicts while eliminating free-running rollout cost.

## Architecture Overview

```
Text / Style prompt
    │
    ▼
Backbone LLM (Global)
    │
    ▼
Decoder LLM (Local)
    │
    ├─ Subset 1: Codebook 0      → coarse semantic & acoustic structure
    ├─ Subset 2: Codebooks 1–3   → mid-level harmonic & timbral structure
    └─ Subset 3: Codebooks 4–7   → fine-grained acoustic detail
```

Each codebook subset is trained with isolated hybrid-token waveform reconstruction (holding all non-target layers at clean ground-truth tokens $y^\star$), its own GRPO KL penalty (`--grpo_beta_groups`), and full-sequence exposure-bias regularization (`--ntp_noise_weight`), controlled via `--layer_groups`. Historical tokens are teacher-forced from perturbed reference audio, reusing the KV cache and avoiding long-prefix free-running rollouts.

## Reward Functions

Two deterministic waveform-space reward signals are combined during training:

- **LogMelL1Reward** — L1 distance on log-mel spectrograms (`n_fft=1024`, `hop_length=256`, `n_mels=80`) between decoded hybrid and reference waveforms.
- **MERTPerceptualReward** — Multi-layer cosine distance in a frozen domain-specific perceptual encoder: `MERT-v1-330M` (layers `{2, 4, 6, 8}`) for Text-to-Song backbones; `WavLM-Large` (layers `{2, 8, 14, 20}`) for TTS backbones.

Final reward: `w_logmel * r_logmel + w_mert * r_mert` (`w_logmel=1.0`, `w_mert=1.0`).

## Repository Structure

```
Arpeggio/
├── trainer/
│   └── grpo_training_layered.py   # Main subset-wise GRPO training loop (FSDP)
├── llm_models/
│   └── model_new.py               # Global-Local AR audio model (Llama3.2 backbone + RVQ decoder)
├── llm_utils/
│   ├── arguments.py               # Training arguments
│   ├── grpo_dataloader.py         # Data loading and batching
│   ├── grpo_probs.py              # Log-probability utilities for GRPO ratio
│   ├── reporter.py                # Metrics aggregation
│   ├── task_definition.py         # Task format definitions
│   ├── tf_runner.py               # Perturbed teacher-forcing runner & intra-frame AR sampling
│   └── train_utils.py             # Checkpointing, LR scheduling, logging
├── tokenizer/
│   ├── abs_tokenizer.py           # Abstract base + load_audio_tokenizer()
│   ├── common.py                  # Shared tokenizer utilities
│   ├── heartcodec/                # Official HeartCodec-OSS encoder and decoder
│   ├── MimiCodec/                 # MimiCodec audio codec
│   └── Text2ID/                   # Text BPE tokenizer
├── scripts/
│   └── run_grpo.sh                # Training launch script
└── data/                          # Local data manifests
```

## Requirements

```bash
pip install -r requirements.txt
```

The bundled HeartCodec implementation comes from [HeartMuLa/heartlib at `1647883`](https://github.com/HeartMuLa/heartlib/tree/164788308875289016d2f7ab46dba7f77a649cf8/src/heartlib/heartcodec) under the [Apache 2.0 license](tokenizer/heartcodec/LICENSE). The training launcher uses [HeartCodec-oss-20260123](https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123) for waveform rewards.

**SwanLab** (experiment tracking) is optional. If not installed, training falls back to TensorBoard only.

## Data Format

Training takes precomputed audio tokens. Each JSON manifest points to files keyed by utterance ID. The launcher accepts a glob of manifests.

```json
{
  "task": "dpo",
  "keys": {
    "muq_seq": "/data/muq.pt",
    "tag_seq": "/data/tags.pt",
    "text_seq": "/data/text_tokens.pt",
    "winner_audio_seq": "/data/winner_tokens.pt",
    "loser_audio_seq": "/data/loser_tokens.pt"
  }
}
```

For the default HeartCodec decoder, each audio tensor is shaped `[8, frames]`. The precomputed IDs and the generator checkpoint must use the RVQ codebooks of the selected decoder.

## Quick Start

1. Fill in the path variables in `scripts/run_grpo.sh`:

```bash
TRAIN_DATA_JSONS="/data/grpo_train/data.*.json"
RESUME_CKPT="/ckpts/pretrained.checkpoint"
BACKBONE_CKPT="/ckpts/llama3_2_1B"
EXP_DIR="/experiments/grpo_run1"
```

2. Launch training. The decoder downloads from Hugging Face by default. Set `AUDIO_TOKENIZER_CKPT` to a local Hugging Face checkpoint directory to use a cached copy.

```bash
bash scripts/run_grpo.sh
```

## Key Hyperparameters

Values shown are for HeartMuLa-3B (matching `scripts/run_grpo.sh`); see Appendix B.2 / Table 6 of the paper for per-backbone settings.

| Argument | Default | Description |
|---|---|---|
| `--backbone_flavor` | `llama-3B` | Backbone LLM size |
| `--decoder_flavor` | `llama-300M` | Decoder LLM size |
| `--num_generations` | `16` | Candidates per prompt ($G$); `32` for UniAudio/Moss-TTS |
| `--grpo_beta_groups` | `"0.02"` | Reference KL penalty $\beta$ per subset (`0.01` for YuE, `0.03` for Moss-TTS) |
| `--grpo_clip_range` | `0.15` | PPO/GRPO importance-ratio clip range $\varepsilon$ (`0.20` for UniAudio/Moss-TTS) |
| `--layer_groups` | `"0/1-3/4-7"` | Codebook subset partition (`"0-2/3-7/8-23/24-31"` for Moss-TTS) |
| `--tf_noise_ratio` | `0.01` | Token corruption rate $\xi$ for perturbed context (`0.02` for Moss-TTS) |
| `--ntp_noise_weight` | `0.25` | $\lambda$: weight on $\mathcal{L}_{\mathrm{reg}}$ relative to GRPO objective |
| `--grpo_max_new_tokens` | `3000` | Max generated audio frames (`512` for TTS) |
| `--learning_rate` | `5e-5` | Initial learning rate (`1e-5` for YuE, `2e-5` for Moss-TTS) |
| `--grad_accum` | `4` | Gradient accumulation steps (`8` for UniAudio/Moss-TTS) |
| `--batch_scale` | `10000` | Token-budget batch scale |
| `--temperature` | `1.0` | Sampling temperature |
| `--top_k` | `100` | Top-$k$ for sampling (`150` for YuE, `50` for UniAudio/Moss-TTS) |
| `--mixed_precision` | `bf16` | Training precision |
| `--data_parallel` | `fsdp` | Distributed strategy |

## Logging

- **TensorBoard**: logs written to `$EXP_DIR/tensorboard/`
- **SwanLab**: enabled via `--swan_project` and `--swan_workspace` args (requires `pip install swanlab`)
- **File log**: `$EXP_DIR/train.log`
