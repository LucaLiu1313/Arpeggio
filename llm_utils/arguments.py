import argparse
import os

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def get_args():
    parser = argparse.ArgumentParser()

    # args for randomness
    parser.add_argument('--seed', type=int, default=2048, help='seed for initializing training.')
    parser.add_argument('--cudnn_deterministic', default=False, action='store_true',
                        help='set cudnn.deterministic True')

    # args for data
    parser.add_argument('--train_data_jsons', type=str, nargs="+",
                        help="list of train data jsons, separated by comma,")
    parser.add_argument('--valid_data_jsons', type=str, nargs="+",
                        help="list of valid data jsons, separated by comma,")
    parser.add_argument('--batch_scale', type=int, default=1000,
                        help="summed sequence length of each batch")
    parser.add_argument('--max_length', type=int, default=1000,
                        help="maximum length of each example sequence. -1 means no constraint.")
    parser.add_argument('--min_length', type=int, default=100,
                        help="minimum length of each example sequence. -1 means no constraint.")
    parser.add_argument('--n_worker', type=int, default=4,
                        help='number of loading workers for each GPU')
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument('--training_dtype', type=int, default=-1)
    parser.add_argument('--minibatch_debug', type=int, default=-1,
                        help="if > 0, truncate the data iterator for debug")

    # args for local model
    parser.add_argument('--audio_card', type=int, default=2050,
                        help='the audio token space of LLM')

    # args for save model and log
    parser.add_argument('--parallel_number', type=int, default=9,
                        help='the number of training streaming')
    parser.add_argument('--empty_token', type=int, default=1024,
                        help='the empty token for semantic')
    parser.add_argument('--pad_token', type=int, default=1025,
                        help='the padding token for semantic')
    parser.add_argument('--csm_pretrained_model', type=str,
                        default=None,
                        help='the pretrained model for CSM')
    parser.add_argument('--semantic_eos', type=int, default=10000,
                        help='the eos token for semantic')
    parser.add_argument('--text_empty_token', type=int, default=1024)
    parser.add_argument('--text_pad_token', type=int, default=1025)
    parser.add_argument('--exp_dir', type=str, default='./log',
                        help='directory of this experiment')
    parser.add_argument('--model_config', type=str, default='configs/llama3.yaml',
                        help='the config file for LLM')
    parser.add_argument('--checkpoint_path', type=str,
                        help='the llama3.2 checkpoints path')
    parser.add_argument('--print_freq', type=int, default=100,
                        help='the print frequency')
    parser.add_argument('--save_interval', type=int, default=10000,
                        help='save a checkpoint within an epoch')
    parser.add_argument('--resume', type=str, default=None,
                        help='whether re-train model')
    parser.add_argument('--backbone_flavor', type=str, default="llama-1B",
                        help='the model size of LLM backbone')
    parser.add_argument('--decoder_flavor', type=str, default="llama-100M",
                        help='the model size of decoder backbone')
    parser.add_argument('--clap_dim', type=int, default=1024,
                        help='the dimension of clap feature')



    # args for training / optimization
    parser.add_argument('--n_epoch', type=int, default=500,
                        help='Total training epoch')
    parser.add_argument('--grad_accum', type=int, default=1,
                        help='help to simulate large batch')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                        help='The learning rate for training')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='clip gradients at this value, or disable if == 0.0')
    parser.add_argument('--warmup_steps', type=int, default=10000,
                        help="step of warmup")
    parser.add_argument('--schedule', type=str, default='cosine',
                        help="the schedule strategy of training")
    parser.add_argument("--weight-decay", type=float, default=5e-2,
                        help="Weight decay to use")
    parser.add_argument("--beta1", type=float, default=0.9,
                        help="beta1 parameter for the Adam optimizer")
    parser.add_argument("--beta2", type=float, default=0.95,
                        help="beta2 parameter for the Adam optimizer")
    parser.add_argument('--data-parallel', type=str, default='fsdp',
                        help='data parallel strategy: fsdp, sdp, hsdp.')
    parser.add_argument('--fsdp_no_auto_wrap', type=str2bool, default=True,
                        help='disable FSDP auto-wrap (single top-level FSDP only)')
    parser.add_argument('--mixed-precision', type=str, default='bf16',
                        help='mixed precision: fp32, tf32, bf16, fp16')
    parser.add_argument('--grad-precision', type=str, default='bf16',
                        help='gradient precision: fp32, tf32, bf16, fp16')
    parser.add_argument('--activation-checkpointing', type=str2bool, default=True,
                        help='use activation checkpointing')
    parser.add_argument("--no-wandb", type=str2bool, default='true',
                        help='whether use wandb')
    parser.add_argument('--cfg_dropout_prob', type=float, default=0.02,
                        help='dropout probability for CFG training')

    # grad probe config
    parser.add_argument('--probe_grad_angle', type=str2bool, default=False,
                        help='enable gradient angle probe')
    parser.add_argument('--probe_every', type=int, default=1,
                        help='probe frequency in steps (0 disables)')
    parser.add_argument('--probe_scope', type=str, default='last_block',
                        help='parameter scope for probe: last_block or all_blocks')
    parser.add_argument('--probe_save_dir', type=str, default=None,
                        help='directory to save probe .pt files (default: exp_dir/probe)')

    # Audio codec used to decode generated tokens for waveform rewards.
    parser.add_argument('--audio_tokenizer_path', type=str, default=None,
                        help='Codec checkpoint path or Hugging Face model ID for heartcodec-oss. '
                             'If not set, will read env AUDIO_TOKENIZER_CKPT.')
    parser.add_argument('--text_tokenizer', type=str, default='llama3-8B',
                        help='the type of text tokenizer')
    parser.add_argument("--gt_token_path", type=str, default=None)
    
    # args for GRPO & teacher forcing
    parser.add_argument('--num_generations', type=int, default=4,
                        help='Number of generations for GRPO')
    parser.add_argument('--grpo_beta', type=float, default=0.0,
                        help='KL penalty coefficient for GRPO')
    parser.add_argument('--layer_groups', type=str, default='0/1-3/4-7',
                        help='Codebook subset partition, e.g. "0/1-3/4-7" or "0-2/3-7/8-23/24-31"')
    parser.add_argument('--group_loss_weights', type=str, default='1.0',
                        help='Loss weight per codebook group')
    parser.add_argument('--max_gen_len', type=int, default=1024,
                        help='Max generation length')
    parser.add_argument('--audio_tokenizer_version', type=str, default='heartcodec-oss',
                        help='Audio tokenizer version')
    parser.add_argument('--grpo_max_new_tokens', type=int, default='512',
                        help='grpo_max_new_tokens')
    parser.add_argument('--tf_noise_ratio',
                        type=float,
                        default=0.1,
                        help='VA-pi style contextual noise ratio applied to TF input audio tokens'
                    )
    parser.add_argument('--ntp_noise_weight',
                        type=float,
                        default=0.0,
                        help='Weight for NTP CE loss on noised positions of lower-level group codebooks. '
                             '0 disables. Requires tf_noise_ratio > 0 to have any effect.'
                    )
    # sampling config (AR rollout / inference)
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-k sampling (0 disables)')
    parser.add_argument('--top_p', type=float, default=0.9,
                        help='Top-p (nucleus) sampling (1.0 disables)')
    parser.add_argument('--rvq_w_logmel', type=float, nargs='+', default=None)
    parser.add_argument('--rvq_w_mq', type=float, nargs='+', default=None)
    parser.add_argument('--rvq_w_aes', type=float, nargs='+', default=None)
    parser.add_argument('--rvq_reward_norm', type=str, default=None)
    # reward / rvq related
    parser.add_argument(
        "--rvq_reward_mode",
        type=str,
        default="piecewise",
        choices=["piecewise", "marginal", "hybrid"],
        help="How to construct per-layer RVQ rewards: piecewise | marginal | hybrid",
    )

    parser.add_argument(
        "--rvq_marginal_assign",
        type=str,
        default="uniform",
        choices=["uniform", "last", "first"],
        help="How to assign marginal reward to layers when using marginal/hybrid mode",
    )

    parser.add_argument(
        "--rvq_marginal_alpha",
        type=float,
        default=0.5,
        help="Weight of marginal reward in hybrid mode (0=piecewise, 1=marginal)",
    )
    parser.add_argument(
        "--rvq_cut_w_logmel",
        type=float,
        nargs='+',
        default=[1.0],
        help="List of logmel weights corresponding to rvq_k_cuts",
    )
    parser.add_argument(
        "--rvq_cut_w_mq",
        type=float,
        nargs='+',
        default=[0.2],
        help="List of music quality weights corresponding to rvq_k_cuts",
    )
    parser.add_argument(
        "--rvq_cut_w_aes",
        type=float,
        nargs='+',
        default=[0.2],
        help="List of aesthetics weights corresponding to rvq_k_cuts",
    )
    
    parser.add_argument(
        "--rvq_k_cuts",
        type=int,
        nargs='+',
        default=[8],
        help="Layer indices where reward changes (e.g., 2 4 8)",
    )

    parser.add_argument("--mert_name", type=str,
                            default="m-a-p/MERT-v1-95M",
                            help="HuggingFace model ID or local path to the MERT model")
    
    parser.add_argument("--mert_crop_seconds", type=float, default=5.0,
                        help="Duration of audio crop for MERT reward (seconds)")
    
    parser.add_argument("--mert_layers", type=int, nargs='+', default= [4, 8, 12, 16, 24],
                        help="Layers of MERT hidden states to use for reward calculation")
    
    parser.add_argument("--mert_layer_weights", type=float, nargs='+', default=[0.2, 0.2, 0.2, 0.2, 0.2],
                        help="Weights for each MERT layer (should sum to 1.0)")
    
    parser.add_argument("--mert_distance", type=str, default="cosine", choices=["cosine", "l2"],
                        help="Distance metric for MERT perceptual loss")
    parser.add_argument(
        '--mert_fixed_start',
        type=str2bool,
        default=False,
        help='Use fixed crop start (0) for MERT to reduce crop randomness during validation'
    )
    
    parser.add_argument("--w_mert", type=float, default=1.0,
                        help="Weight for the MERT perceptual reward component")
    
    parser.add_argument("--w_logmel", type=float, default=1.0,
                        help="Weight for the Log-Mel L1 reward component")
    parser.add_argument(
        '--grpo_beta_groups',
        type=str,
        default="0.01,0.01,0.005",
        help='Comma-separated KL betas per group, e.g. "0.01,0.03,0.06" (overrides grpo_beta)'
    )

    # ============================================================================
    # ============================================================================
    parser.add_argument('--reward_type', type=str, default='huber_smooth',
                        choices=['huber_smooth', 'piecewise_linear', 'hybrid', 'steep_exp', 'original_exp'],
                        help='Reward function type. Recommended: huber_smooth')

    parser.add_argument('--huber_delta', type=float, default=0.4,
                        help='Delta parameter for Huber reward (0.3-0.5 recommended)')

    parser.add_argument('--hybrid_threshold', type=float, default=0.5,
                        help='Threshold for hybrid reward (PER below uses exp, above uses linear)')
    parser.add_argument('--hybrid_alpha_low', type=float, default=0.5,
                        help='Alpha for exponential part in hybrid reward')

    parser.add_argument('--steep_alpha', type=float, default=3.0,
                        help='Alpha for steep exponential reward')
    parser.add_argument('--penalty_weight', type=float, default=0.3,
                        help='Penalty weight for steep_exp reward')
    parser.add_argument('--penalty_threshold', type=float, default=0.5,
                        help='Penalty threshold for steep_exp reward')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--per_reward_alpha', type=float, default=1.0,
                        help='[DEPRECATED] PER reward alpha for exp(-alpha * per). Use --reward_type instead')
    parser.add_argument('--per_max', type=float, default=2.0,
                        help='Clamp PER into [0, per_max] before reward. Increased to 2.0 to avoid hiding bad samples')
    parser.add_argument('--per_fail_value', type=float, default=2.0,
                        help='PER fallback value when calculation fails. Increased to 2.0 to match per_max')
    parser.add_argument('--per_max_chars', type=int, default=10000,
                        help='Max chars for PER text to avoid extreme length')
    parser.add_argument('--per_temp_dir', type=str, default=None,
                        help='Temporary directory for PER wavs (default: exp_dir/per_tmp)')
    parser.add_argument('--per_keep_wav', type=str2bool, default=False,
                        help='Keep temporary wavs used for PER')
    parser.add_argument('--per_debug', type=str2bool, default=True,
                        help='Enable detailed PER debug logging')
    parser.add_argument('--per_debug_save', type=str2bool, default=False,
                        help='Save debug wav/text pairs for PER analysis')
    parser.add_argument('--per_debug_save_every', type=int, default=50,
                        help='Save PER debug pairs every N steps (0 = every step)')
    parser.add_argument('--per_debug_save_limit', type=int, default=2,
                        help='Max number of debug pairs to save per step')
    
    # ============================================================================
    # ============================================================================
    parser.add_argument('--use_mf_reward', type=str2bool, default=False,
                        help='Enable Music Flamingo reward model')
    parser.add_argument('--mf_model_path', type=str, default=None,
                        help='Path to Music Flamingo model checkpoint')
    parser.add_argument('--mf_max_new_tokens', type=int, default=256,
                        help='Max new tokens for MF reward inference')
    parser.add_argument('--mf_w_quality', type=float, default=1.0,
                        help='Weight for MF quality dimension reward')
    parser.add_argument('--mf_w_tag', type=float, default=1.0,
                        help='Weight for MF tag-following dimension reward')
    parser.add_argument('--mf_debug', type=str2bool, default=True,
                        help='Enable detailed MF reward debug logging')
    parser.add_argument('--mf_save_every', type=int, default=1,
                        help='Save full MF output text every N samples (1=every sample, 0=disable)')
    parser.add_argument('--mf_pairwise', type=str2bool, default=False,
                        help='Use pairwise MF reward (all-pairs win-rate) instead of pointwise scoring')
    parser.add_argument('--mf_pair_clip_secs', type=float, default=100.0,
                        help='Seconds to crop each clip before pairwise concat; two clips split MF max window (~200s)')
    parser.add_argument('--use_clap_reward', type=str2bool, default=False,
                        help='Use CLAP audio-text cosine similarity as reward instead of MF tag_sim')
    parser.add_argument('--clap_model_path', type=str, default=None,
                        help='Path to CLAP model for audio-text reward')
    parser.add_argument('--clap_reward_weight', type=float, default=1.0,
                        help='Weight for CLAP audio-text cosine similarity reward')
    parser.add_argument('--aes_reward_weight', type=float, default=1.0,
                        help='Weight for audiobox aesthetics reward')
    parser.add_argument('--per_reward_weight', type=float, default=1.0,
                        help='Weight for PER (phoneme error rate) reward')
    parser.add_argument('--sample_rate', type=int, default=48000,
                        help='Audio sample rate (Hz) for reward computation')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--use_cmi_reward', type=str2bool, default=False,
                        help='Enable CMI reward model (MuQ-MuLan based)')
    parser.add_argument('--cmi_model_path', type=str, default=None,
                        help='Path to CMI model checkpoint')
    parser.add_argument('--cmi_save_dir', type=str, default=None,
                        help='Directory to save CMI reward debug outputs (default: exp_dir/cmi_debug)')
    parser.add_argument('--cmi_save_every', type=int, default=1,
                        help='Save full CMI output every N samples (1=every sample, 0=disable)')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--use_pam_reward', type=str2bool, default=False,
                        help='Enable PAM reward model (CLAP-based audio quality, no-reference)')
    parser.add_argument('--pam_repo_path', type=str,
                        default=None,
                        help='Path to PAM repo root (added to sys.path); required when --use_pam_reward=true')
    parser.add_argument('--pam_model_fp', type=str, default=None,
                        help='Path to CLAP_weights_2023.pth; None = auto-download from HuggingFace')
    parser.add_argument('--pam_save_dir', type=str, default=None,
                        help='Directory to save PAM reward debug outputs')
    parser.add_argument('--pam_save_every', type=int, default=1,
                        help='Save PAM output every N samples (1=every sample, 0=disable)')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--clamp3_model_path', type=str, default=None,
                        help='Path to CLaMP3 model checkpoint for audio-text similarity reward')
    parser.add_argument('--mert_model_path', type=str, default='m-a-p/MERT-v1-95M',
                        help='Path to MERT model (HuggingFace model name or local path)')
    parser.add_argument('--reward_w_clap', type=float, default=1.0,
                        help='Weight for CLAP reward component in final reward')
    parser.add_argument('--reward_w_clamp3', type=float, default=1.0,
                        help='Weight for CLaMP3 reward component in final reward')
    parser.add_argument('--mq_debug', type=str2bool, default=True,
                        help='Enable detailed reward debug logging (kept for backward compat)')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--grpo_clip_range', type=float, default=0.2,
                        help='PPO-style clip range for GRPO ratio clipping')
    parser.add_argument('--grpo_adv_clip_max', type=float, default=5.0,
                        help='Max absolute value to clamp advantages')

    parser.add_argument('--use_fw_reward_combination', type=str2bool, default=True,
                        help='Use Frank-Wolfe gradient combination across reward components. If false, use direct summed reward for GRPO advantage.')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--debug_freq', type=int, default=5,
                        help='Log debug info every N batches (0 disables)')
    parser.add_argument('--debug_sync', type=str2bool, default=False,
                        help='Enable cross-rank sync debug checks')
    parser.add_argument('--debug', type=str2bool, default=False,
                        help='Enable verbose debug logging')

    # ============================================================================
    # ============================================================================
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='SwanLab experiment name')
    parser.add_argument('--swan_project', type=str, default='music-llm-grpo',
                        help='SwanLab project name')
    parser.add_argument('--swan_workspace', type=str, default=None,
                        help='SwanLab workspace name')
    parser.add_argument('--swan_description', type=str, default='GRPO training for Music LLM',
                        help='SwanLab experiment description')


      # ============================================================================
    # ============================================================================
    parser.add_argument('--gradmon_enable', type=str2bool, default=False,
                        help='Enable RVQ gradient monitor (saves stats for offline plots)')
    parser.add_argument('--gradmon_interval', type=int, default=50,
                        help='Log gradient stats every N optimizer steps')
    parser.add_argument('--gradmon_layer_patterns', type=str, default='rvq,codebook,quantizer',
                        help='Comma-separated substrings to match RVQ layers to monitor')
    parser.add_argument('--gradmon_heatmap_layers', type=int, default=8,
                        help='Max number of layers to include in cosine heatmap (to cap memory)')
    parser.add_argument('--gradmon_mode', type=str, default='async',
                        choices=['sync', 'async'],
                        help='Grad monitor mode: sync blocks rank0 write on step; async writes in background thread')
    parser.add_argument('--gradmon_async_queue_size', type=int, default=8,
                        help='Queue size for async grad monitor writer')
    parser.add_argument('--gradmon_max_entries_per_step', type=int, default=0,
                        help='Max monitored entries per step (0 means no cap)')
    parser.add_argument('--gradmon_sample_elems_per_tensor', type=int, default=0,
                        help='Sample up to this many elements per tensor when computing stats (0 means full tensor)')
    parser.add_argument('--gradmon_cos_max_elems_per_layer', type=int, default=131072,
                        help='Max elements per layer for cosine vectors to limit CPU copy cost')


    parser.add_argument('--gapo_p', type=float, default=1.0,
                        help='GAPO gradient scaling exponent p, grad <- grad / (||grad||+eps)^p')
    parser.add_argument('--pgapo_lambda', type=str, default='',
                        help='Optional preference weights for [per,mq,aes,clap], e.g. "1,1,1,1"')
    parser.add_argument('--gapo_eps', type=float, default=1e-6,
                        help='Numerical epsilon for GAPO scaling and QP stabilization')
    parser.add_argument('--gapo_qp_iters', type=int, default=20,
                        help='Iterations for Frank-Wolfe QP solver in GAPO')
    


    parser.add_argument("--max_samples", type=int, default=10000,
                   help="Max number of samples to process; <=0 means all.")
    parser.add_argument("--score_key", type=str, default="reward_var",
                   choices=["reward_var", "reward_std", "reward_range"],
                   help="Information score used for ranking.")
    parser.add_argument("--select_mode", type=str, default="none",
                   choices=["none", "top", "bottom", "limo"])
    parser.add_argument("--keep_count", type=int, default=0)
    parser.add_argument("--limo_quality_q_low", type=float, default=0.10,
                   help="Lower quantile gate on reward_mean for `limo` mode.")
    parser.add_argument("--limo_quality_q_high", type=float, default=0.95,
                   help="Upper quantile gate on reward_mean for `limo` mode.")
    parser.add_argument("--limo_info_weight", type=float, default=1.0,
                   help="Weight of info_score term in `limo` ranking.")
    parser.add_argument("--limo_quality_weight", type=float, default=0.3,
                   help="Weight of reward_mean term in `limo` ranking.")
    parser.add_argument("--limo_balance_weight", type=float, default=0.2,
                   help="Penalty weight for component imbalance in `limo` ranking.")


    args = parser.parse_args()

    # ---------- Normalize tokenizer path ----------
    if args.audio_tokenizer_path is None:
        args.audio_tokenizer_path = os.environ.get("AUDIO_TOKENIZER_CKPT", None)

    # ---------- Debug artifact aliases ----------
    # Reuse existing PER debug args for tag debug artifact dumping.
    # Keep tag_debug_* names as internal aliases for backward compatibility.
    args.tag_debug_every = int(getattr(args, "tag_debug_every", None) or (args.per_debug_save_every if args.per_debug_save else 0))
    args.tag_debug_num_samples = int(getattr(args, "tag_debug_num_samples", None) or args.per_debug_save_limit)
    args.tag_debug_all_ranks = bool(getattr(args, "tag_debug_all_ranks", False))

    return args
