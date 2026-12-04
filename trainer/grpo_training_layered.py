"""
The grpo-training script for music LLM
Based on DPO training script.
"""

import os
import time
import math
import pickle
import numpy as np
import yaml
import inspect
import torch
import argparse
import logging
import json
import functools
import copy
import threading
import queue
import re
from pathlib import Path
from collections import Counter
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import AutoModel, Wav2Vec2FeatureExtractor
import torchaudio
import contextlib

import sys
import os

# SwanLab is optional — install with: pip install swanlab
try:
    import swanlab
    _SWANLAB_AVAILABLE = True
except ImportError:
    swanlab = None
    _SWANLAB_AVAILABLE = False

# Ensure project root is on sys.path when running directly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from llm_utils.grpo_dataloader import get_data_iterator_tokenizer_vocabulary
from llm_utils.tf_runner import TFRunner
from tokenizer.abs_tokenizer import load_audio_tokenizer
import torch._dynamo
from llm_models.model_new import ModelArgs, Model, CrossEntropyAndAccuracy_zero, CrossEntropyAndAccuracy_residual
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy, MixedPrecision, StateDictType, FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy, size_based_auto_wrap_policy
from llm_utils.train_utils import to_device
from llm_utils.train_utils import (
    seed_everything,
    setup_logging,
    yaml_no_alias_safe_dump,
    save_checkpoint,
    maybe_resume_checkpoint,
    WarmupLR,
    str2bool,
    find_data_jsons,
    save_model
)
from llm_utils.reporter import Reporter
from llm_utils.arguments import get_args
from safetensors.torch import load_model
from torch.utils.tensorboard import SummaryWriter
from typing import List, Tuple, Dict, Optional
# FSDPGradProbe is defined locally as StrictGradProbe below


class SwanLabLoggingHandler(logging.Handler):
    """Mirror Python logging records to SwanLab as Text logs (rank0 only)."""
    def __init__(self, enabled: bool = True, prefix: str = "log"):
        super().__init__()
        self.enabled = bool(enabled)
        self.prefix = prefix

    def emit(self, record: logging.LogRecord):
        if not self.enabled or not _SWANLAB_AVAILABLE:
            return
        try:
            msg = self.format(record)
            level = record.levelname.lower()
            key = f"{self.prefix}/{level}"
            swanlab.log({key: swanlab.Text(msg)})
        except Exception:
            pass


def init_swanlab_and_attach_logger(args):
    """
    Init SwanLab on rank0, disable on other ranks.
    Optionally attach a SwanLab handler to mirror python logging as Text logs.
    SwanLab is optional — if not installed, this function is a no-op.
    """
    if not _SWANLAB_AVAILABLE:
        logging.info("[SwanLab] not installed, skipping init.")
        return

    mode = "cloud"
    if dist.is_initialized() and dist.get_rank() != 0:
        mode = "disabled"

    exp_name = getattr(args, "experiment_name", None)
    if not exp_name:
        exp_name = Path(args.exp_dir).name if hasattr(args, "exp_dir") else "grpo_run"

    swanlab.init(
        project=getattr(args, "swan_project", "music-llm-grpo"),
        workspace=getattr(args, "swan_workspace", None),
        experiment_name=exp_name,
        description=getattr(args, "swan_description", "GRPO training for Music LLM"),
        config=vars(args),
        logdir=os.path.join(args.exp_dir, "swanlog") if hasattr(args, "exp_dir") else "swanlog",
        mode=mode,
    )

    # Attach WITHOUT removing existing handlers (file/console remain).
    # Default: no text upload; only charts/scalars go to SwanLab.
    enable_text = bool(getattr(args, "swan_text_logs", False)) and (mode != "disabled")
    if enable_text:
        h = SwanLabLoggingHandler(enabled=True, prefix="log")
        h.setLevel(logging.INFO)
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logging.getLogger().addHandler(h)


# ============================================================================
# Utility Functions
# ============================================================================

def _is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _log_rank0(msg: str):
    if _is_rank0():
        logging.info(msg)


def _tensor_info(name: str, t: torch.Tensor, with_stats: bool = False) -> str:
    if t is None:
        return f"{name}=None"
    if not torch.is_tensor(t):
        return f"{name}={type(t)}"
    info = f"{name} shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"
    if with_stats and t.numel() > 0:
        if t.is_floating_point():
            t_float = t.float()
            info += (
                f" mean={t_float.mean().item():.4f}"
                f" std={t_float.std().item():.4f}"
                f" min={t_float.min().item():.4f}"
                f" max={t_float.max().item():.4f}"
            )
        else:
            info += f" min={t.min().item()} max={t.max().item()}"
    return info


def _cuda_mem_info() -> str:
    if not torch.cuda.is_available():
        return "cuda_mem=NA"
    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    return f"cuda_mem_alloc={allocated:.1f}MB reserved={reserved:.1f}MB"


def _build_layer_groups(K: int, group_spec: Optional[str] = None) -> List[List[int]]:
    """
    Build contiguous layer groups for RVQ codebooks.
    - Default: 3 groups (for K=8 -> [0,1], [2,3,4], [5,6,7])
    - Optional spec format: "0-1,2-4,5-7"
    """
    if K <= 0:
        return []
    if group_spec:
        groups = []
        norm_spec = str(group_spec).replace("/", ",")
        for part in norm_spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                start = int(a.strip())
                end = int(b.strip())
                if end < start:
                    start, end = end, start
                groups.append(list(range(start, end + 1)))
            else:
                groups.append([int(part)])
        if not groups:
            raise ValueError(f"Invalid group_spec={group_spec}")
        return groups

    if K == 8:
        return [list(range(0, 2)), list(range(2, 5)), list(range(5, 8))]

    num_groups = 3
    base = K // num_groups
    rem = K % num_groups
    sizes = [base] * num_groups
    for i in range(rem):
        idx = min(num_groups - 1, i + 1)
        sizes[idx] += 1
    groups = []
    start = 0
    for sz in sizes:
        if sz <= 0:
            continue
        groups.append(list(range(start, min(K, start + sz))))
        start += sz
    if start < K:
        groups[-1].extend(list(range(start, K)))
    return groups


class GradMonitor:
    """
    Lightweight gradient monitor for RVQ layers.
    - Saves per-layer norm^2, variance, norm share.
    - Optionally saves cross-layer cosine heatmap (padded to max layer length).
    - Rank0 only; uses FSDP.summon_full_params to gather full grads safely.
    """
    def __init__(
        self,
        model: nn.Module,
        patterns: str,
        save_dir: str,
        interval: int = 50,
        heatmap_max_layers: int = 8,
        enable: bool = True,
        rank: int = 0,
        log_first: bool = True,
        debug: bool = False,
        save_cos: bool = False,
        mode: str = "sync",
        async_queue_size: int = 8,
        max_entries_per_step: int = 0,
        sample_elems_per_tensor: int = 0,
        cos_max_elems_per_layer: int = 131072,
        save_extra_metrics: bool = True,
        rvq_groups: Optional[List[List[int]]] = None,
    ):
        self.enable = bool(enable)
        self.interval = max(1, int(interval))
        self.heatmap_max_layers = max(1, int(heatmap_max_layers))
        self.rank = int(rank)
        self.log_first = bool(log_first)
        self.debug = bool(debug)
        self.save_cos = bool(save_cos)
        self.mode = str(mode).strip().lower() if mode is not None else "sync"
        if self.mode not in ("sync", "async"):
            self.mode = "sync"
        self.async_queue_size = max(1, int(async_queue_size))
        self.max_entries_per_step = max(0, int(max_entries_per_step))
        self.sample_elems_per_tensor = max(0, int(sample_elems_per_tensor))
        self.cos_max_elems_per_layer = max(0, int(cos_max_elems_per_layer))
        self.save_extra_metrics = bool(save_extra_metrics)
        self._reported_disabled = False
        self._reported_non_rank0 = False
        self._async_dropped = 0
        self._writer_queue = None
        self._writer_thread = None
        self._prev_vec_by_name: Dict[str, torch.Tensor] = {}
        self._running_stats_by_name: Dict[str, Dict[str, float]] = {}
        self.save_dir = Path(save_dir)
        self.rvq_groups = [list(map(int, g)) for g in (rvq_groups or []) if len(g) > 0]
        self._rvq_idx_to_group = {}
        for gid, g in enumerate(self.rvq_groups):
            for idx in g:
                self._rvq_idx_to_group[int(idx)] = int(gid)
        self.patterns = [p.strip().lower() for p in str(patterns).split(",") if p.strip()]
        self.layers: List[Tuple[str, nn.Module]] = self._collect_layers(model)
        self.param_layers: List[Tuple[str, torch.nn.Parameter]] = self._collect_params(model, self.layers)
        if self.rank == 0:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        if self.rank == 0 and self.enable and self.mode == "async":
            self._writer_queue = queue.Queue(maxsize=self.async_queue_size)
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                name="gradmon-writer",
                daemon=True,
            )
            self._writer_thread.start()
        if self.rank == 0:
            n_total = len(self.layers) + len(self.param_layers)
            if n_total == 0:
                logging.warning("[GRADMON] No layers matched; monitor disabled.")
                self.enable = False
            else:
                def _preview(names, limit=6):
                    return names[:limit] + (["..."] if len(names) > limit else [])
                mod_names = [n for n, _ in self.layers]
                par_names = [n for n, _ in self.param_layers]
                logging.info(
                    f"[GRADMON] enable={self.enable} mode={self.mode} interval={self.interval} save_cos={self.save_cos} "
                    f"patterns={self.patterns} modules={len(self.layers)} params={len(self.param_layers)} "
                    f"max_entries_per_step={self.max_entries_per_step} sample_elems_per_tensor={self.sample_elems_per_tensor} "
                    f"cos_max_elems_per_layer={self.cos_max_elems_per_layer} save_extra_metrics={self.save_extra_metrics} "
                    f"rvq_groups={self.rvq_groups} "
                    f"module_sample={_preview(mod_names)} param_sample={_preview(par_names)}"
                )

    def _collect_layers(self, model: nn.Module) -> List[Tuple[str, nn.Module]]:
        hits = []
        for name, module in model.named_modules():
            lname = name.lower()
            if not any(pat in lname for pat in self.patterns):
                continue
            # skip empty modules
            has_param = any(p.requires_grad for p in module.parameters(recurse=False))
            if not has_param:
                continue
            hits.append((name, module))
        return hits

    def _collect_params(self, model: nn.Module, module_layers: List[Tuple[str, nn.Module]]) -> List[Tuple[str, torch.nn.Parameter]]:
        """Collect standalone parameters matching patterns but not already covered by matched modules."""
        covered = set(id(p) for _, m in module_layers for p in m.parameters(recurse=False))
        hits = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in covered:
                continue
            lname = name.lower()
            if not any(pat in lname for pat in self.patterns):
                continue
            hits.append((name, p))
        return hits

    def maybe_log(self, step: int):
        if not self.enable:
            if self.debug and (not self._reported_disabled):
                logging.info("[GRADMON][DBG] skip maybe_log: monitor disabled (enable=False).")
                self._reported_disabled = True
            return
        if self.rank != 0:
            if self.debug and (not self._reported_non_rank0):
                logging.info(
                    f"[GRADMON][DBG] skip maybe_log on rank={self.rank}; only rank0 collects/saves to avoid stalls."
                )
                self._reported_non_rank0 = True
            return

        should_log = (step == 1 and self.log_first) or (step % self.interval == 0)
        if not should_log:
            if self.debug and ((step <= 5) or (step % self.interval == 1)):
                logging.info(
                    f"[GRADMON][DBG] skip step={step}: interval={self.interval} log_first={self.log_first}"
                )
            return

        if self.debug:
            logging.info(f"[GRADMON][DBG] trigger step={step} interval={self.interval}")
        try:
            self._log(step)
        except Exception as e:
            if self.debug:
                logging.exception(f"[GRADMON][DBG] logging failed at step {step}: {e}")
            else:
                logging.warning(f"[GRADMON] logging failed at step {step}: {e}")

    def should_log(self, step: int) -> bool:
        if not self.enable:
            return False
        return (step == 1 and self.log_first) or (step % self.interval == 0)

    def requires_barrier(self) -> bool:
        return bool(self.enable and self.mode == "sync")

    def close(self):
        if self._writer_thread is None or self._writer_queue is None:
            return
        try:
            self._writer_queue.put(None, timeout=10.0)
            self._writer_thread.join(timeout=30.0)
            if self._writer_thread.is_alive():
                logging.warning("[GRADMON] async writer did not exit cleanly before timeout.")
            elif self._async_dropped > 0:
                logging.warning(f"[GRADMON] async queue full, dropped {self._async_dropped} monitor payload(s).")
        except Exception as e:
            logging.warning(f"[GRADMON] close async writer failed: {e}")

    def _writer_loop(self):
        while True:
            item = self._writer_queue.get()
            if item is None:
                self._writer_queue.task_done()
                return
            try:
                self._save_payload(item)
            except Exception as e:
                logging.warning(f"[GRADMON] async save failed: {e}")
            finally:
                self._writer_queue.task_done()

    def _maybe_sample_1d(self, t: torch.Tensor, target_elems: int) -> Tuple[torch.Tensor, float]:
        n = int(t.numel())
        if target_elems <= 0 or n <= target_elems:
            return t, 1.0
        step = max(1, math.ceil(n / float(target_elems)))
        sampled = t[::step]
        if sampled.numel() <= 0:
            return t[:1], float(n)
        scale = float(n) / float(sampled.numel())
        return sampled, scale

    def _extract_rvq_group_id(self, name: str) -> int:
        if not self._rvq_idx_to_group:
            return -1
        m = re.search(r"audio_head\[(\d+)\]", name)
        if m is None:
            return -1
        idx = int(m.group(1))
        return int(self._rvq_idx_to_group.get(idx, -1))

    def _update_running_norm_stats(self, name: str, grad_norm: float) -> Tuple[float, float, float]:
        st = self._running_stats_by_name.get(name)
        if st is None:
            st = {"n": 0.0, "mean": 0.0, "m2": 0.0}
            self._running_stats_by_name[name] = st
        st["n"] += 1.0
        delta = grad_norm - st["mean"]
        st["mean"] += delta / st["n"]
        delta2 = grad_norm - st["mean"]
        st["m2"] += delta * delta2
        if st["n"] > 1:
            var = max(st["m2"] / (st["n"] - 1.0), 0.0)
            std = math.sqrt(var)
        else:
            std = 0.0
        cv = std / (abs(st["mean"]) + 1e-12)
        return float(st["mean"]), float(std), float(cv)

    def _drift_metrics(self, name: str, cur_vec: torch.Tensor) -> Tuple[float, float, float]:
        prev = self._prev_vec_by_name.get(name)
        self._prev_vec_by_name[name] = cur_vec.detach().cpu()
        if prev is None:
            return float("nan"), float("nan"), float("nan")
        n = min(int(prev.numel()), int(cur_vec.numel()))
        if n <= 0:
            return float("nan"), float("nan"), float("nan")
        a = prev[:n].to(cur_vec.device).float()
        b = cur_vec[:n].float()
        an = torch.linalg.norm(a).item()
        bn = torch.linalg.norm(b).item()
        if an <= 0.0 or bn <= 0.0:
            cos = float("nan")
        else:
            cos = float(torch.dot(a, b).item() / (an * bn + 1e-12))
        rel_l2 = float(torch.linalg.norm(b - a).item() / (an + 1e-12))
        sign_agree = float((torch.sign(a) == torch.sign(b)).float().mean().item())
        return cos, rel_l2, sign_agree

    def _save_payload(self, payload: Dict[str, object]):
        step = int(payload["step"])
        save_path = self.save_dir / f"gradmon_step{step:07d}.npz"
        np.savez_compressed(save_path, **payload)
        logging.info(f"[GRADMON] saved {save_path} (layers={len(payload.get('layer_names', []))})")
        if self.debug:
            file_exists = save_path.exists()
            file_size = save_path.stat().st_size if file_exists else -1
            logging.info(
                f"[GRADMON][DBG] saved_check step={step} path={save_path} "
                f"exists={file_exists} size={file_size}"
            )

    def _emit_payload(self, payload: Dict[str, object]):
        if self.mode == "async" and self._writer_queue is not None:
            try:
                self._writer_queue.put_nowait(payload)
                return
            except queue.Full:
                self._async_dropped += 1
                if self.debug:
                    logging.warning(
                        f"[GRADMON][DBG] async queue full; drop step={int(payload['step'])} "
                        f"dropped_total={self._async_dropped}"
                    )
                return
        self._save_payload(payload)

    @torch.no_grad()
    def _log(self, step: int):
        names = []
        norm2_list = []
        var_list = []
        grad_norm_list = []
        update_ratio_list = []
        snr_list = []
        running_mean_list = []
        running_std_list = []
        running_cv_list = []
        drift_cos_list = []
        drift_rel_l2_list = []
        sign_agreement_list = []
        group_id_list = []
        vector_entries: List[Tuple[str, torch.Tensor, int]] = []
        group_norm2_acc: Dict[int, float] = {}

        module_with_grad = 0
        module_without_grad = 0
        module_grad_tensors = 0
        param_with_grad = 0
        param_without_grad = 0

        if self.debug:
            logging.info(
                f"[GRADMON][DBG] _log start step={step} save_dir={self.save_dir} "
                f"module_targets={len(self.layers)} param_targets={len(self.param_layers)} save_cos={self.save_cos}"
            )

        def _stats_from_tensors(tensors: List[torch.Tensor]) -> Optional[Tuple[float, float]]:
            total_count = 0
            total_sum = 0.0
            total_sumsq = 0.0
            for t in tensors:
                tf_full = t.detach().float().reshape(-1)
                n_full = int(tf_full.numel())
                if n_full <= 0:
                    continue
                tf, scale = self._maybe_sample_1d(tf_full, self.sample_elems_per_tensor)
                total_count += n_full
                total_sum += float(tf.sum().item()) * scale
                total_sumsq += float((tf * tf).sum().item()) * scale
            if total_count <= 0:
                return None
            mean = total_sum / float(total_count)
            var = max(total_sumsq / float(total_count) - mean * mean, 0.0)
            return total_sumsq, var

        for name, module in self.layers:
            if self.max_entries_per_step > 0 and len(names) >= self.max_entries_per_step:
                break
            # recurse=False keeps this monitor lightweight and avoids repeatedly
            # traversing child params when parent/child names both match patterns.
            param_pairs = [(p, p.grad) for p in module.parameters(recurse=False) if p.grad is not None]
            grads = [g for _, g in param_pairs]
            if not grads:
                module_without_grad += 1
                continue
            module_with_grad += 1
            module_grad_tensors += len(grads)

            stats = _stats_from_tensors(grads)
            if stats is None:
                continue
            norm2, var = stats
            names.append(name)
            norm2_list.append(norm2)
            var_list.append(var)

            gid = self._extract_rvq_group_id(name)
            group_id_list.append(gid)
            if gid >= 0:
                group_norm2_acc[gid] = group_norm2_acc.get(gid, 0.0) + float(norm2)

            flat = None
            if self.save_cos or self.save_extra_metrics:
                flat = torch.cat([g.detach().float().reshape(-1) for g in grads], dim=0)
                if self.cos_max_elems_per_layer > 0:
                    flat, _ = self._maybe_sample_1d(flat, self.cos_max_elems_per_layer)
                if flat.numel() > 0:
                    flat = flat.cpu()
                    vector_entries.append((name, flat, gid))

            grad_norm = math.sqrt(max(float(norm2), 0.0))
            weight_norm2 = 0.0
            for p, _ in param_pairs:
                pw = p.detach().float()
                weight_norm2 += float((pw * pw).sum().item())
            weight_norm = math.sqrt(max(weight_norm2, 0.0))
            update_ratio = grad_norm / (weight_norm + 1e-12)

            if flat is not None and flat.numel() > 1:
                flat_f = flat.float()
                snr = float(flat_f.abs().mean().item() / (flat_f.std(unbiased=False).item() + 1e-12))
                drift_cos, drift_rel_l2, sign_agree = self._drift_metrics(name, flat_f)
            else:
                snr = float("nan")
                drift_cos, drift_rel_l2, sign_agree = float("nan"), float("nan"), float("nan")

            r_mean, r_std, r_cv = self._update_running_norm_stats(name, grad_norm)
            grad_norm_list.append(grad_norm)
            update_ratio_list.append(update_ratio)
            snr_list.append(snr)
            running_mean_list.append(r_mean)
            running_std_list.append(r_std)
            running_cv_list.append(r_cv)
            drift_cos_list.append(drift_cos)
            drift_rel_l2_list.append(drift_rel_l2)
            sign_agreement_list.append(sign_agree)

        for name, p in self.param_layers:
            if self.max_entries_per_step > 0 and len(names) >= self.max_entries_per_step:
                break
            if p.grad is None:
                param_without_grad += 1
                continue
            param_with_grad += 1
            grad = p.grad.detach().float()

            if "audio_head" in name and grad.dim() >= 1 and grad.shape[0] > 1:
                for idx in range(grad.shape[0]):
                    if self.max_entries_per_step > 0 and len(names) >= self.max_entries_per_step:
                        break
                    gi = grad[idx]
                    stats = _stats_from_tensors([gi])
                    if stats is None:
                        continue
                    norm2, var = stats
                    entry_name = f"[param]{name}[{idx}]"
                    names.append(entry_name)
                    norm2_list.append(norm2)
                    var_list.append(var)
                    gid = self._extract_rvq_group_id(entry_name)
                    group_id_list.append(gid)
                    if gid >= 0:
                        group_norm2_acc[gid] = group_norm2_acc.get(gid, 0.0) + float(norm2)

                    flat = None
                    if self.save_cos or self.save_extra_metrics:
                        flat = gi.reshape(-1)
                        if self.cos_max_elems_per_layer > 0:
                            flat, _ = self._maybe_sample_1d(flat, self.cos_max_elems_per_layer)
                        if flat.numel() > 0:
                            flat = flat.cpu()
                            vector_entries.append((entry_name, flat, gid))

                    grad_norm = math.sqrt(max(float(norm2), 0.0))
                    weight_norm = float(torch.linalg.norm(p.detach().float()[idx]).item())
                    update_ratio = grad_norm / (weight_norm + 1e-12)

                    if flat is not None and flat.numel() > 1:
                        flat_f = flat.float()
                        snr = float(flat_f.abs().mean().item() / (flat_f.std(unbiased=False).item() + 1e-12))
                        drift_cos, drift_rel_l2, sign_agree = self._drift_metrics(entry_name, flat_f)
                    else:
                        snr = float("nan")
                        drift_cos, drift_rel_l2, sign_agree = float("nan"), float("nan"), float("nan")

                    r_mean, r_std, r_cv = self._update_running_norm_stats(entry_name, grad_norm)
                    grad_norm_list.append(grad_norm)
                    update_ratio_list.append(update_ratio)
                    snr_list.append(snr)
                    running_mean_list.append(r_mean)
                    running_std_list.append(r_std)
                    running_cv_list.append(r_cv)
                    drift_cos_list.append(drift_cos)
                    drift_rel_l2_list.append(drift_rel_l2)
                    sign_agreement_list.append(sign_agree)
                continue

            stats = _stats_from_tensors([grad])
            if stats is None:
                continue
            norm2, var = stats
            entry_name = f"[param]{name}"
            names.append(entry_name)
            norm2_list.append(norm2)
            var_list.append(var)
            gid = self._extract_rvq_group_id(entry_name)
            group_id_list.append(gid)
            if gid >= 0:
                group_norm2_acc[gid] = group_norm2_acc.get(gid, 0.0) + float(norm2)

            flat = None
            if self.save_cos or self.save_extra_metrics:
                flat = grad.reshape(-1)
                if self.cos_max_elems_per_layer > 0:
                    flat, _ = self._maybe_sample_1d(flat, self.cos_max_elems_per_layer)
                if flat.numel() > 0:
                    flat = flat.cpu()
                    vector_entries.append((entry_name, flat, gid))

            grad_norm = math.sqrt(max(float(norm2), 0.0))
            weight_norm = float(torch.linalg.norm(p.detach().float()).item())
            update_ratio = grad_norm / (weight_norm + 1e-12)

            if flat is not None and flat.numel() > 1:
                flat_f = flat.float()
                snr = float(flat_f.abs().mean().item() / (flat_f.std(unbiased=False).item() + 1e-12))
                drift_cos, drift_rel_l2, sign_agree = self._drift_metrics(entry_name, flat_f)
            else:
                snr = float("nan")
                drift_cos, drift_rel_l2, sign_agree = float("nan"), float("nan"), float("nan")

            r_mean, r_std, r_cv = self._update_running_norm_stats(entry_name, grad_norm)
            grad_norm_list.append(grad_norm)
            update_ratio_list.append(update_ratio)
            snr_list.append(snr)
            running_mean_list.append(r_mean)
            running_std_list.append(r_std)
            running_cv_list.append(r_cv)
            drift_cos_list.append(drift_cos)
            drift_rel_l2_list.append(drift_rel_l2)
            sign_agreement_list.append(sign_agree)

        if self.debug:
            logging.info(
                f"[GRADMON][DBG] grad availability step={step}: "
                f"module_with_grad={module_with_grad} module_without_grad={module_without_grad} "
                f"module_grad_tensors={module_grad_tensors} "
                f"param_with_grad={param_with_grad} param_without_grad={param_without_grad} "
                f"collected_entries={len(names)}"
            )

        if not names:
            if self.rank == 0:
                logging.warning(
                    f"[GRADMON] Step {step}: no grads available for matched layers "
                    f"(module_with_grad={module_with_grad}, param_with_grad={param_with_grad})."
                )
            return

        total_norm2 = sum(norm2_list) + 1e-12
        norm_share = [n / total_norm2 for n in norm2_list]

        cos_mat = None
        global_eff_rank = float("nan")
        global_neg_cos_ratio = float("nan")
        if len(vector_entries) > 1:
            sel_vecs = [v for _, v, _ in vector_entries[: self.heatmap_max_layers]]
            max_len = max(t.numel() for t in sel_vecs)
            padded = []
            for t in sel_vecs:
                if t.numel() < max_len:
                    t = F.pad(t, (0, max_len - t.numel()))
                padded.append(t)
            stacked = torch.stack(padded, dim=0).float()
            stacked = F.normalize(stacked, dim=1, eps=1e-12)
            cos_t = torch.matmul(stacked, stacked.transpose(0, 1))
            if self.save_cos:
                cos_mat = cos_t.cpu().numpy()

            if self.save_extra_metrics:
                tri = torch.triu_indices(cos_t.size(0), cos_t.size(1), offset=1)
                if tri.size(1) > 0:
                    vals = cos_t[tri[0], tri[1]]
                    global_neg_cos_ratio = float((vals < 0).float().mean().item())
                gram = torch.matmul(stacked, stacked.transpose(0, 1))
                eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
                eigsum = float(eigvals.sum().item())
                if eigsum > 0.0:
                    p = eigvals / eigsum
                    ent = -(p * (p + 1e-12).log()).sum()
                    global_eff_rank = float(torch.exp(ent).item())

        group_ids = []
        group_norm2 = []
        group_norm_share = []
        group_cos = np.array([])
        group_neg_cos_ratio = float("nan")
        if self.save_extra_metrics and group_norm2_acc:
            group_ids = sorted(group_norm2_acc.keys())
            group_norm2 = [float(group_norm2_acc[g]) for g in group_ids]
            denom = sum(group_norm2) + 1e-12
            group_norm_share = [x / denom for x in group_norm2]

        if self.save_extra_metrics and vector_entries and self._rvq_idx_to_group:
            group_vecs = {}
            for _, v, gid in vector_entries:
                if gid < 0:
                    continue
                group_vecs.setdefault(gid, []).append(v)
            if len(group_vecs) > 1:
                gids = sorted(group_vecs.keys())
                merged = []
                for gid in gids:
                    gvec = torch.cat(group_vecs[gid], dim=0).float()
                    if self.cos_max_elems_per_layer > 0:
                        gvec, _ = self._maybe_sample_1d(gvec, self.cos_max_elems_per_layer)
                    merged.append(gvec)
                max_len = max(t.numel() for t in merged)
                padded = []
                for t in merged:
                    if t.numel() < max_len:
                        t = F.pad(t, (0, max_len - t.numel()))
                    padded.append(t)
                gstack = torch.stack(padded, dim=0)
                gstack = F.normalize(gstack, dim=1, eps=1e-12)
                gcos = torch.matmul(gstack, gstack.transpose(0, 1))
                group_cos = gcos.cpu().numpy()
                tri = torch.triu_indices(gcos.size(0), gcos.size(1), offset=1)
                if tri.size(1) > 0:
                    vals = gcos[tri[0], tri[1]]
                    group_neg_cos_ratio = float((vals < 0).float().mean().item())

        if self.rank == 0:
            payload = dict(
                step=int(step),
                timestamp=float(time.time()),
                layer_names=np.array(names),
                norm2=np.array(norm2_list, dtype=np.float32),
                var=np.array(var_list, dtype=np.float32),
                norm_share=np.array(norm_share, dtype=np.float32),
                grad_norm=np.array(grad_norm_list, dtype=np.float32),
                update_to_weight_ratio=np.array(update_ratio_list, dtype=np.float32),
                snr=np.array(snr_list, dtype=np.float32),
                running_norm_mean=np.array(running_mean_list, dtype=np.float32),
                running_norm_std=np.array(running_std_list, dtype=np.float32),
                running_norm_cv=np.array(running_cv_list, dtype=np.float32),
                drift_cos=np.array(drift_cos_list, dtype=np.float32),
                drift_rel_l2=np.array(drift_rel_l2_list, dtype=np.float32),
                sign_agreement=np.array(sign_agreement_list, dtype=np.float32),
                rvq_group_id=np.array(group_id_list, dtype=np.int32),
                rvq_group_ids=np.array(group_ids, dtype=np.int32) if group_ids else np.array([], dtype=np.int32),
                rvq_group_norm2=np.array(group_norm2, dtype=np.float32) if group_norm2 else np.array([], dtype=np.float32),
                rvq_group_norm_share=np.array(group_norm_share, dtype=np.float32) if group_norm_share else np.array([], dtype=np.float32),
                rvq_group_cos=group_cos if isinstance(group_cos, np.ndarray) else np.array([]),
                rvq_group_neg_cos_ratio=np.array(group_neg_cos_ratio, dtype=np.float32),
                effective_rank=np.array(global_eff_rank, dtype=np.float32),
                neg_cos_ratio=np.array(global_neg_cos_ratio, dtype=np.float32),
                cos=cos_mat if cos_mat is not None else np.array([]),
            )
            self._emit_payload(payload)


class StrictGradProbe:
    """
    Low-frequency strict gradient probe:
    - Computes exact group gradients via autograd.grad (no approximation vectors).
    - Aggregates dot/norm statistics globally with all_reduce.
    - Emits probe metrics for rigorous conclusions.
    """
    def __init__(
        self,
        model: nn.Module,
        enable: bool,
        every: int,
        scope: str,
        rank: int,
        save_dir: Optional[str],
        debug: bool = False,
    ):
        self.enable = bool(enable) and int(every) > 0
        self.every = max(1, int(every))
        self.scope = str(scope or "all_blocks")
        self.rank = int(rank)
        self.debug = bool(debug)
        self.model = model  # kept for FSDP summon_full_params
        self.params, self.param_names = self._select_params(model, self.scope)
        self.save_dir = None
        if save_dir:
            self.save_dir = Path(save_dir)
        if self.save_dir is not None and self.rank == 0:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        if self.rank == 0:
            logging.info(
                f"[SPROBE] enable={self.enable} every={self.every} scope={self.scope} "
                f"selected_params={len(self.params)} save_dir={self.save_dir}"
            )

    def _select_params(self, model: nn.Module, scope: str):
        all_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if (not all_params) or scope == "all_blocks":
            return [p for _, p in all_params], [n for n, _ in all_params]

        if scope == "last_block":
            best_idx = -1
            for n, _ in all_params:
                for m in re.finditer(r"(?:layers|blocks)\.(\d+)", n):
                    best_idx = max(best_idx, int(m.group(1)))
            sel = []
            for n, p in all_params:
                if ("audio_head" in n) or (best_idx >= 0 and (f".layers.{best_idx}." in n or f".blocks.{best_idx}." in n)):
                    sel.append((n, p))
            if not sel:
                keep = max(1, len(all_params) // 10)
                sel = all_params[-keep:]
            return [p for _, p in sel], [n for n, _ in sel]

        return [p for _, p in all_params], [n for n, _ in all_params]

    def should_probe(self, step: int) -> bool:
        return bool(self.enable and (int(step) % self.every == 0))

    def _allreduce_sum(self, t: torch.Tensor):
        if dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    @torch.no_grad()
    def _save(self, step: int, payload: Dict[str, object]):
        if self.save_dir is None or self.rank != 0:
            return
        path = self.save_dir / f"strict_probe_step{int(step):07d}.npz"
        np.savez_compressed(path, **payload)
        if self.debug:
            logging.info(f"[SPROBE][DBG] saved {path}")

    def run(
        self,
        step: int,
        group_losses: List[torch.Tensor],
        group_labels: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        if (not self.enable) or (len(group_losses) == 0) or (len(self.params) == 0):
            return {}

        G = len(group_losses)
        P = len(self.params)
        device = group_losses[0].device
        d64 = torch.float64
        is_fsdp = isinstance(self.model, FSDP)

        dot      = torch.zeros((G, G), device=device, dtype=d64)
        norm2    = torch.zeros((G,),   device=device, dtype=d64)
        sum_abs  = torch.zeros((G,),   device=device, dtype=d64)
        sum_v    = torch.zeros((G,),   device=device, dtype=d64)
        sumsq_v  = torch.zeros((G,),   device=device, dtype=d64)
        n_v      = torch.zeros((G,),   device=device, dtype=d64)
        weight_norm2 = torch.zeros((), device=device, dtype=d64)

        # CPU storage: one float32 tensor per (param, group). Avoids holding G
        # full GPU copies simultaneously.
        saved: List[Optional[torch.Tensor]] = [None] * (P * G)

        for p in self.params:
            pf = p.detach().float()
            weight_norm2 += (pf * pf).sum().to(d64)

        def _accum(gi: int) -> None:
            for p_idx, p in enumerate(self.params):
                gf = p.grad
                if gf is None:
                    continue
                gf = gf.detach().to(torch.float32)
                norm2[gi]   += (gf * gf).sum().to(d64)
                sum_abs[gi] += gf.abs().sum().to(d64)
                sum_v[gi]   += gf.sum().to(d64)
                sumsq_v[gi] += (gf * gf).sum().to(d64)
                n_v[gi]     += float(gf.numel())
                dot[gi, gi] += (gf * gf).sum().to(d64)
                for prev in range(gi):
                    pg = saved[p_idx * G + prev]
                    if pg is not None:
                        dv = (gf * pg.to(device)).sum().to(d64)
                        dot[gi, prev] += dv
                        dot[prev, gi] += dv
                saved[p_idx * G + gi] = gf.cpu()

        for gi, loss in enumerate(group_losses):
            for p in self.params:
                if p.grad is not None:
                    p.grad.zero_()
            loss.backward(retain_graph=True)
            if is_fsdp:
                with FSDP.summon_full_params(self.model, with_grads=True, writeback=False):
                    _accum(gi)
            else:
                _accum(gi)

        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

        # Second CPU pass: dot_with_total and sign agreement.
        dot_with_total = torch.zeros((G,), device=device, dtype=d64)
        sign_same      = torch.zeros((G,), device=device, dtype=d64)
        sign_cnt       = torch.zeros((G,), device=device, dtype=d64)
        total_norm2    = torch.zeros((),   device=device, dtype=d64)

        for p_idx in range(P):
            gvecs = [saved[p_idx * G + gi] for gi in range(G)]
            gtotal = None
            for gf in gvecs:
                if gf is None:
                    continue
                gtotal = gf if gtotal is None else (gtotal + gf)
            if gtotal is None:
                continue
            total_norm2 += (gtotal * gtotal).sum().to(d64)
            for gi in range(G):
                gf = gvecs[gi]
                if gf is None:
                    continue
                dot_with_total[gi] += (gf * gtotal).sum().to(d64)
                sign_same[gi] += (torch.sign(gf) == torch.sign(gtotal)).float().sum().to(d64)
                sign_cnt[gi]  += float(gf.numel())

        del saved

        self._allreduce_sum(dot)
        self._allreduce_sum(norm2)
        self._allreduce_sum(dot_with_total)
        self._allreduce_sum(sign_same)
        self._allreduce_sum(sign_cnt)
        self._allreduce_sum(sum_abs)
        self._allreduce_sum(sum_v)
        self._allreduce_sum(sumsq_v)
        self._allreduce_sum(n_v)
        self._allreduce_sum(total_norm2)
        self._allreduce_sum(weight_norm2)

        norms = torch.sqrt(norm2.clamp_min(0.0))
        denom = torch.outer(norms, norms) + 1e-12
        cos   = dot / denom

        tri = torch.triu_indices(G, G, offset=1, device=device)
        if tri.size(1) > 0:
            pair_vals = cos[tri[0], tri[1]]
            neg_ratio = float((pair_vals < 0).float().mean().item())
            mean_cos  = float(pair_vals.mean().item())
        else:
            neg_ratio = float("nan")
            mean_cos  = float("nan")

        try:
            # Add small diagonal regularization to handle ill-conditioned dot matrices
            # (e.g. when some groups produce near-zero or near-parallel gradients).
            dot_reg = dot + torch.eye(G, device=device, dtype=d64) * 1e-8 * (dot.diagonal().max().clamp_min(1e-12))
            eigvals = torch.linalg.eigvalsh(dot_reg).clamp_min(0.0)
        except torch.linalg.LinAlgError:
            eigvals = torch.zeros(G, device=device, dtype=d64)
        eigsum  = float(eigvals.sum().item())
        if eigsum > 0.0:
            p_dist = eigvals / eigsum
            ent      = -(p_dist * (p_dist + 1e-12).log()).sum()
            eff_rank = float(torch.exp(ent).item())
        else:
            eff_rank = float("nan")

        contrib      = dot_with_total / (total_norm2 + 1e-12)
        update_ratio = norms / (torch.sqrt(weight_norm2.clamp_min(0.0)) + 1e-12)
        sign_agree   = sign_same / (sign_cnt + 1e-12)
        mean_abs     = sum_abs / (n_v + 1e-12)
        mean_v_      = sum_v   / (n_v + 1e-12)
        std_v        = torch.sqrt((sumsq_v / (n_v + 1e-12) - mean_v_ * mean_v_).clamp_min(0.0))
        snr          = mean_abs / (std_v + 1e-12)

        labels = group_labels if (group_labels is not None and len(group_labels) == G) else [f"g{i}" for i in range(G)]
        out = {
            "probe_group_cos_mean":      mean_cos,
            "probe_group_neg_cos_ratio": neg_ratio,
            "probe_effective_rank":      eff_rank,
        }
        for i, lb in enumerate(labels):
            key = lb.replace("/", "_")
            out[f"probe_norm_{key}"]         = float(norms[i].item())
            out[f"probe_contrib_{key}"]      = float(contrib[i].item())
            out[f"probe_update_ratio_{key}"] = float(update_ratio[i].item())
            out[f"probe_sign_agree_{key}"]   = float(sign_agree[i].item())
            out[f"probe_snr_{key}"]          = float(snr[i].item())

        payload = {
            "step":               np.array(int(step), dtype=np.int64),
            "group_labels":       np.array(labels),
            "group_norm":         norms.detach().cpu().numpy(),
            "group_cos":          cos.detach().cpu().numpy(),
            "group_contrib":      contrib.detach().cpu().numpy(),
            "group_update_ratio": update_ratio.detach().cpu().numpy(),
            "group_sign_agree":   sign_agree.detach().cpu().numpy(),
            "group_snr":          snr.detach().cpu().numpy(),
            "group_neg_cos_ratio": np.array(neg_ratio, dtype=np.float32),
            "effective_rank":      np.array(eff_rank,  dtype=np.float32),
        }
        self._save(step=step, payload=payload)
        return out


class AudioCodecAdapter:

    def __init__(
        self,
        audio_tokenizer_path: str,
        audio_tokenizer_version: str,
        device,
        semantic_eos: int,
        audio_num_codebooks: int,
        debug: bool = False,
    ):
        self.device = device
        self.semantic_eos = int(semantic_eos)
        self.audio_tokenizer_version = audio_tokenizer_version
        self.audio_num_codebooks = int(audio_num_codebooks)
        self.debug = bool(debug)

        self._audio_tokenizer = load_audio_tokenizer(
            model_path=audio_tokenizer_path,
            audio_tokenizer_version=audio_tokenizer_version,
            device=device,
        )
        if audio_tokenizer_version == "heartcodec-oss":
            num_quantizers = self._audio_tokenizer.config.num_quantizers
            if audio_num_codebooks != num_quantizers:
                raise ValueError(
                    f"HeartCodec expects {num_quantizers} audio codebooks, got {audio_num_codebooks}."
                )

    def _dbg(self, msg: str):
        # ✅ MIN MOD: use logging so it goes to both local logs and SwanLab
        if self.debug and (not dist.is_initialized() or dist.get_rank() == 0):
            logging.info(msg)

    @torch.no_grad()
    def _detok_kt(
        self,
        tokens_kt: torch.Tensor,
        steps=10,
        guidance_scale=1.25,
        min_duration=29.76,
        codebook_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """tokens_kt: (K,T)"""
        if codebook_indices is not None:
            # ResidualVQ masks index -1, so omitted codebooks add no embedding.
            full_tokens = tokens_kt.new_full((self.audio_num_codebooks, tokens_kt.shape[-1]), -1)
            full_tokens[codebook_indices] = tokens_kt
            tokens_kt = full_tokens
        wav = self._audio_tokenizer.detokenize(
            tokens_kt,
            duration=min_duration,
            num_steps=steps,
            guidance_scale=guidance_scale,
            disable_progress=True,
        )

        if isinstance(wav, (list, tuple)):
            wav = wav[0]
        if not torch.is_tensor(wav):
            wav = torch.tensor(wav)

        if wav.dim() == 2:
            if wav.shape[0] in (1, 2):
                wav = wav.mean(dim=0)
            elif wav.shape[1] in (1, 2):
                wav = wav.mean(dim=1)
            else:
                wav = wav.reshape(-1)
        elif wav.dim() > 2:
            wav = wav.reshape(-1)

        wav = wav.contiguous().view(-1)
        return wav.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _normalize_tokens_to_btc(self, x: torch.Tensor, pad_token: int) -> torch.Tensor:
        """
         BTC: [N, T, K]
        -  [N, C, T] (BCT) ->  [N, T, C]
        -  [N, T, C] (BTC)
        -  C == K+1text streaming
        - clamp  [0, pad_token-1]
        """
        if x.dim() != 3:
            raise ValueError(f"[DETOK ERROR] tokens must be 3D, got shape={tuple(x.shape)}")

        x = x.to(self.device).long()

        # BCT -> BTC
        if x.shape[1] in (self.audio_num_codebooks, self.audio_num_codebooks + 1) and x.shape[2] > x.shape[1]:
            self._dbg(f"[DETOK DEBUG] BCT detected {tuple(x.shape)} -> transpose to BTC")
            x = x.transpose(1, 2).contiguous()

        N, T, C = x.shape

        # drop last text col if exists
        if C == self.audio_num_codebooks + 1:
            self._dbg(f"[DETOK DEBUG] extra text col: C={C} -> keep K={self.audio_num_codebooks}")
            x = x[:, :, : self.audio_num_codebooks].contiguous()
            C = self.audio_num_codebooks

        if C != self.audio_num_codebooks:
            raise RuntimeError(
                f"[DETOK ERROR] codebook mismatch: expect K={self.audio_num_codebooks}, got C={C} | shape={tuple(x.shape)}"
            )

        pad_val = int(pad_token)
        eos_val = int(self.semantic_eos)
        valid = (x != pad_val) & (x != eos_val)
        x = torch.where(valid, torch.clamp(x, min=0, max=pad_val - 1), x)
        return x

    @torch.no_grad()
    def detok_from_btc(
        self,
        tokens_btc: torch.Tensor,
        prompt_lengths: torch.Tensor,
        pad_token: int,
        trim_eos: bool = True,
        steps: int = 10,
        guidance_scale: float = 1.25,
        min_duration: float = 29.76,
        drop_allpad_frames: bool = True,
        codebook_indices: Optional[List[int]] = None,
    ):
        detok_debug = bool(self.debug)

        def _dbg_detok(msg: str):
            if detok_debug and (not dist.is_initialized() or dist.get_rank() == 0):
                logging.info(msg)

        x = self._normalize_tokens_to_btc(tokens_btc, pad_token=pad_token)
        N, T, K = x.shape

        pl = prompt_lengths.to(self.device).long()
        if pl.shape[0] != N:
            raise RuntimeError(f"[DETOK ERROR] prompt_lengths shape {tuple(pl.shape)} != N={N}")

        idx = None
        if codebook_indices is not None:
            idx = [int(i) for i in codebook_indices]
            idx = [i for i in idx if 0 <= i < self.audio_num_codebooks]
            if not idx:
                idx = None

        wavs = []
        lens = []

        for i in range(N):
            p = int(pl[i].item())
            p = max(0, min(p, T))

            tok_tc = x[i, p:, :]  # [T_resp, K]

            if idx is not None:
                tok_tc_sel = tok_tc[:, idx]
                tok_kt = tok_tc_sel.transpose(0, 1).contiguous()
            else:
                tok_kt = tok_tc.transpose(0, 1).contiguous()

            if tok_kt.numel() == 0:
                w = torch.zeros(1, device=self.device, dtype=torch.float32)
                wavs.append(w)
                lens.append(1)
                continue

            # if trim_eos and tok_kt.numel() > 0:
            #     is_eos_frame = torch.all(tok_kt == int(self.semantic_eos), dim=0)
            #     eos_idx = torch.where(is_eos_frame)[0]
            #     if eos_idx.numel() > 0:
            #         tok_kt = tok_kt[:, : int(eos_idx[0])]
            _dbg_detok(f"[DETOK] T_before={tok_kt.shape[1]}")
            if tok_kt.numel() > 0:
                _dbg_detok(
                    f"[DETOK] before: tok_kt shape={tuple(tok_kt.shape)} "
                    f"pad_frames={(tok_kt==int(pad_token)).any(dim=0).float().mean().item():.4f} "
                    f"eos_frames={(tok_kt==int(self.semantic_eos)).all(dim=0).float().mean().item():.4f}"
                )
                if drop_allpad_frames:
                    pad_frame = torch.any(tok_kt == int(pad_token), dim=0)
                    tok_kt = tok_kt[:, ~pad_frame]
                _dbg_detok(f"[DETOK] T_after_pad={tok_kt.shape[1]}")

                if trim_eos and tok_kt.numel() > 0:
                    eos_frame = torch.any(tok_kt == int(self.semantic_eos), dim=0)

                    # tail_idx = torch.arange(T, device=tok_kt.device) >= (T - tail)
                    # eos_frame = eos_frame & tail_idx

                    eos_idx = torch.where(eos_frame)[0]
                    if eos_idx.numel() > 0:
                        tok_kt = tok_kt[:, : int(eos_idx[0])]
                _dbg_detok(f"[DETOK] T_after_eos={tok_kt.shape[1]}")
                _dbg_detok(f"[DETOK] after : tok_kt shape={tuple(tok_kt.shape)}")
            else:
                _dbg_detok("[DETOK] T_after_pad=0")
                _dbg_detok("[DETOK] T_after_eos=0")

            if tok_kt.numel() == 0:
                w = torch.zeros(1, device=self.device, dtype=torch.float32)
                wavs.append(w)
                lens.append(1)
                continue

            w = self._detok_kt(
                tok_kt,
                steps=steps,
                guidance_scale=guidance_scale,
                min_duration=min_duration,
                codebook_indices=idx,
            )
            wavs.append(w)
            lens.append(int(w.numel()))

        Tmax = max(lens) if lens else 1
        out = torch.zeros((N, Tmax), device=self.device, dtype=torch.float32)
        for i, w in enumerate(wavs):
            if w.dim() != 1:
                w = w.contiguous().view(-1)
            out[i, : w.numel()] = w

        return out, torch.tensor(lens, device=self.device, dtype=torch.long)

def get_prompt_length(response_mask: torch.Tensor) -> torch.Tensor:
    if response_mask.dim() not in [2, 3]:
        raise ValueError(f"Invalid response_mask dimension: {response_mask.dim()}. Expected 2 or 3.")
    if not response_mask.any():
        return torch.zeros(response_mask.size(0), device=response_mask.device, dtype=torch.long)
    if response_mask.dim() == 3:
        mask_2d = response_mask.any(dim=-1)
    else:
        mask_2d = response_mask
    mask_2d = mask_2d.long()
    prompt_lengths = torch.argmax(mask_2d, dim=1)
    return prompt_lengths


def get_log_prob_per_sequence(logits, labels, response_mask, valid_mask):
    """
     response  log-probsum over time (+ codebooks if exists)

    logits: [..., V]
    labels: [...]
    response_mask: [N, T] bool (True means in response region)
    valid_mask: same shape as labels (or broadcastable), bool (True means label should be counted)
    """
    target_device = logits.device
    labels = labels.to(target_device)
    response_mask = response_mask.to(target_device)
    valid_mask = valid_mask.to(target_device)

    log_probs = torch.log_softmax(logits.float(), dim=-1)

    # gather -> shape == labels
    token_log_probs = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)

    # response_mask: [N,T] -> expand to match token_log_probs dims
    final_mask = response_mask
    while final_mask.dim() < token_log_probs.dim():
        final_mask = final_mask.unsqueeze(-1)

    # valid_mask should be broadcastable to token_log_probs
    while valid_mask.dim() < token_log_probs.dim():
        valid_mask = valid_mask.unsqueeze(-1)

    final_mask = final_mask & valid_mask

    # masked sum
    token_log_probs = token_log_probs.masked_fill(~final_mask, 0.0)
    seq_lp = token_log_probs.sum(dim=tuple(range(1, token_log_probs.dim())))
    return seq_lp


def get_log_prob_per_sequence_no_full_softmax(logits, labels, response_mask, valid_mask):
    """
    Same as get_log_prob_per_sequence, but uses logsumexp+gather (no full softmax).
    """
    target_device = logits.device
    labels = labels.to(target_device)
    response_mask = response_mask.to(target_device)
    valid_mask = valid_mask.to(target_device)

    token_log_probs = gather_logprob_no_full_softmax(logits, labels)

    final_mask = response_mask
    while final_mask.dim() < token_log_probs.dim():
        final_mask = final_mask.unsqueeze(-1)
    while valid_mask.dim() < token_log_probs.dim():
        valid_mask = valid_mask.unsqueeze(-1)

    final_mask = final_mask & valid_mask
    token_log_probs = token_log_probs.masked_fill(~final_mask, 0.0)
    seq_lp = token_log_probs.sum(dim=tuple(range(1, token_log_probs.dim())))
    return seq_lp

def get_filtered_log_prob_per_sequence(
    logits,
    labels,
    response_mask,
    valid_mask,
    temperature,
    top_k,
    top_p,
    tf_runner,
):
    """logprob from filtered (temp/topk/topp) distribution, summed over response region."""
    target_device = logits.device
    labels = labels.to(target_device)
    response_mask = response_mask.to(target_device)
    valid_mask = valid_mask.to(target_device)

    temp = float(max(temperature, 1e-5))
    logits = logits / temp
    logits = tf_runner._top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    token_log_probs = tf_runner._gather_logprob(logits, labels)

    final_mask = response_mask
    while final_mask.dim() < token_log_probs.dim():
        final_mask = final_mask.unsqueeze(-1)
    while valid_mask.dim() < token_log_probs.dim():
        valid_mask = valid_mask.unsqueeze(-1)

    final_mask = final_mask & valid_mask
    token_log_probs = token_log_probs.masked_fill(~final_mask, 0.0)
    seq_lp = token_log_probs.sum(dim=tuple(range(1, token_log_probs.dim())))
    return seq_lp


def get_filtered_log_prob_per_token(
    logits,
    labels,
    temperature,
    top_k,
    top_p,
    tf_runner,
):
    """logprob from filtered (temp/topk/topp) distribution, per token."""
    temp = float(max(temperature, 1e-5))
    logits = logits / temp
    logits = tf_runner._top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    return tf_runner._gather_logprob(logits, labels)

def gather_logprob_no_full_softmax(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Compute log p(labels) without constructing full softmax probs.
    logits: [..., V], labels: [...]
    returns: log-prob with shape == labels
    """
    target_device = logits.device
    labels = labels.to(device=target_device, dtype=torch.long)
    log_denom = torch.logsumexp(logits, dim=-1).to(torch.float32)
    log_num = torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1).to(torch.float32)
    return log_num - log_denom


def group_logprob_and_kl(
    c0_logits: torch.Tensor,
    ci_logits: Optional[torch.Tensor],
    ref_c0_logits: torch.Tensor,
    ref_ci_logits: Optional[torch.Tensor],
    labels_audio: torch.Tensor,
    response_mask_2d: torch.Tensor,
    pad_token: int,
    group_indices: List[int],
    tf_runner: TFRunner,
    temperature: float,
    top_k: int,
    top_p: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute group-level logprob (policy/ref) and KL for selected codebook indices.
    Returns:
      logp_new: [N]
      logp_ref: [N]
      kl_seq:   [N]  (unfiltered KL on selected group tokens)
    """
    device = c0_logits.device
    N = labels_audio.shape[0]
    zeros = torch.zeros((N,), device=device, dtype=torch.float32)

    if not group_indices:
        return zeros, zeros.clone(), zeros.clone()

    # Use None-accumulation to preserve autograd graph (in-place ops on
    # zeros leaves would sever the gradient path to model parameters).
    acc_logp_new: Optional[torch.Tensor] = None
    acc_logp_ref: Optional[torch.Tensor] = None
    acc_kl_seq: Optional[torch.Tensor] = None

    c0_labels = labels_audio[:, :, 0]
    c0_valid = (c0_labels != int(pad_token))
    if 0 in group_indices:
        c0_lp_tok = get_filtered_log_prob_per_token(
            logits=c0_logits,
            labels=c0_labels,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            tf_runner=tf_runner,
        )
        ref_c0_lp_tok = get_filtered_log_prob_per_token(
            logits=ref_c0_logits,
            labels=c0_labels,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            tf_runner=tf_runner,
        )
        mask = response_mask_2d & c0_valid
        term_new = (c0_lp_tok * mask.float()).sum(dim=1)
        term_ref = (ref_c0_lp_tok * mask.float()).sum(dim=1)
        acc_logp_new = term_new if acc_logp_new is None else acc_logp_new + term_new
        acc_logp_ref = term_ref if acc_logp_ref is None else acc_logp_ref + term_ref

        c0_kl_seq, _ = masked_token_kl_from_logits(
            policy_logits=c0_logits,
            ref_logits=ref_c0_logits,
            response_mask_2d=response_mask_2d,
            valid_mask=c0_valid,
            reduction="sum",
        )
        acc_kl_seq = c0_kl_seq if acc_kl_seq is None else acc_kl_seq + c0_kl_seq

    if ci_logits is not None and ci_logits.numel() > 0:
        n_cb = int(ci_logits.shape[2])
        ci_labels = labels_audio[:, :, 1:1 + n_cb]
        ci_valid = (ci_labels != int(pad_token))
        group_ci = [i - 1 for i in group_indices if i > 0 and (i - 1) < n_cb]
        if group_ci:
            sel = torch.tensor(group_ci, device=device, dtype=torch.long)
            ci_lp_tok = get_filtered_log_prob_per_token(
                logits=ci_logits,
                labels=ci_labels,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                tf_runner=tf_runner,
            )
            ref_ci_lp_tok = get_filtered_log_prob_per_token(
                logits=ref_ci_logits,
                labels=ci_labels,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                tf_runner=tf_runner,
            )
            ci_lp_sel = ci_lp_tok.index_select(2, sel)
            ref_ci_lp_sel = ref_ci_lp_tok.index_select(2, sel)
            ci_valid_sel = ci_valid.index_select(2, sel)
            mask = response_mask_2d.unsqueeze(-1) & ci_valid_sel
            term_new = (ci_lp_sel * mask.float()).sum(dim=(1, 2))
            term_ref = (ref_ci_lp_sel * mask.float()).sum(dim=(1, 2))
            acc_logp_new = term_new if acc_logp_new is None else acc_logp_new + term_new
            acc_logp_ref = term_ref if acc_logp_ref is None else acc_logp_ref + term_ref

            pol_ci = ci_logits.index_select(2, sel)
            ref_ci = ref_ci_logits.index_select(2, sel)
            ci_kl_seq, _ = masked_token_kl_from_logits(
                policy_logits=pol_ci,
                ref_logits=ref_ci,
                response_mask_2d=response_mask_2d,
                valid_mask=ci_valid_sel,
                reduction="sum",
            )
            acc_kl_seq = ci_kl_seq if acc_kl_seq is None else acc_kl_seq + ci_kl_seq

    logp_new = acc_logp_new if acc_logp_new is not None else zeros
    logp_ref = acc_logp_ref if acc_logp_ref is not None else zeros.clone()
    kl_seq   = acc_kl_seq   if acc_kl_seq   is not None else zeros.clone()

    # normalize KL to per-token average
    # count valid response tokens across selected group codebooks
    n_tok = torch.zeros_like(zeros)
    c0_labels = labels_audio[:, :, 0]
    if 0 in group_indices:
        mask_c0 = response_mask_2d & (c0_labels != int(pad_token))
        n_tok = n_tok + mask_c0.float().sum(dim=1)
    if ci_logits is not None and ci_logits.numel() > 0:
        n_cb = int(ci_logits.shape[2])
        ci_labels = labels_audio[:, :, 1:1 + n_cb]
        ci_valid = (ci_labels != int(pad_token))
        group_ci = [i - 1 for i in group_indices if i > 0 and (i - 1) < n_cb]
        if group_ci:
            sel = torch.tensor(group_ci, device=zeros.device, dtype=torch.long)
            ci_valid_sel = ci_valid.index_select(2, sel)
            mask_ci = response_mask_2d.unsqueeze(-1) & ci_valid_sel
            n_tok = n_tok + mask_ci.float().sum(dim=(1, 2))
    kl_seq = kl_seq / n_tok.clamp_min(1.0)

    return logp_new, logp_ref, kl_seq


def group_logprob_from_logits(
    c0_logits: torch.Tensor,
    ci_logits: Optional[torch.Tensor],
    labels_audio: torch.Tensor,
    response_mask_2d: torch.Tensor,
    pad_token: int,
    group_indices: List[int],
    tf_runner: TFRunner,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """
    Compute group-level logprob for selected codebook indices.
    Returns:
      logp: [N]
    """
    device = c0_logits.device
    N = labels_audio.shape[0]
    logp = torch.zeros((N,), device=device, dtype=torch.float32)

    if not group_indices:
        return logp

    c0_labels = labels_audio[:, :, 0]
    c0_valid = (c0_labels != int(pad_token))
    if 0 in group_indices:
        c0_lp_tok = get_filtered_log_prob_per_token(
            logits=c0_logits,
            labels=c0_labels,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            tf_runner=tf_runner,
        )
        mask = response_mask_2d & c0_valid
        logp += (c0_lp_tok * mask.float()).sum(dim=1)

    if ci_logits is not None and ci_logits.numel() > 0:
        n_cb = int(ci_logits.shape[2])
        ci_labels = labels_audio[:, :, 1:1 + n_cb]
        ci_valid = (ci_labels != int(pad_token))
        group_ci = [i - 1 for i in group_indices if i > 0 and (i - 1) < n_cb]
        if group_ci:
            sel = torch.tensor(group_ci, device=device, dtype=torch.long)
            ci_lp_tok = get_filtered_log_prob_per_token(
                logits=ci_logits,
                labels=ci_labels,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                tf_runner=tf_runner,
            )
            ci_lp_sel = ci_lp_tok.index_select(2, sel)
            ci_valid_sel = ci_valid.index_select(2, sel)
            mask = response_mask_2d.unsqueeze(-1) & ci_valid_sel
            logp += (ci_lp_sel * mask.float()).sum(dim=(1, 2))

    return logp


def group_logprob_per_token_from_logits(
    c0_logits: torch.Tensor,
    ci_logits: Optional[torch.Tensor],
    labels_audio: torch.Tensor,
    pad_token: int,
    group_indices: List[int],
    tf_runner: TFRunner,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """
    Compute per-token logprob for selected codebook indices.
    Returns:
      logp_tok: [N, T, K] (zeros for non-group indices)
    """
    device = c0_logits.device
    N, T, K = labels_audio.shape
    zeros = torch.zeros((N, T, K), device=device, dtype=torch.float32)

    if not group_indices:
        return zeros

    # Build logp_tok via pure arithmetic ops to preserve the autograd graph.
    # In-place indexed assignment (logp_tok[:,:,k] = ...) on a zeros leaf
    # severs gradients; we instead sum masked contributions per slot.
    acc: Optional[torch.Tensor] = None

    c0_labels = labels_audio[:, :, 0]
    if 0 in group_indices:
        c0_lp_tok = get_filtered_log_prob_per_token(
            logits=c0_logits,
            labels=c0_labels,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            tf_runner=tf_runner,
        ).to(torch.float32)  # [N, T]
        # Place into slot 0 by padding with zeros for other K slots.
        slot_mask = zeros.clone()
        slot_mask[:, :, 0] = 1.0
        contrib = c0_lp_tok.unsqueeze(-1) * slot_mask  # [N, T, K]
        acc = contrib if acc is None else acc + contrib

    if ci_logits is not None and ci_logits.numel() > 0:
        n_cb = int(ci_logits.shape[2])
        ci_labels = labels_audio[:, :, 1:1 + n_cb]
        group_ci = [i - 1 for i in group_indices if i > 0 and (i - 1) < n_cb]
        if group_ci:
            sel = torch.tensor(group_ci, device=device, dtype=torch.long)
            ci_lp_tok = get_filtered_log_prob_per_token(
                logits=ci_logits,
                labels=ci_labels,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                tf_runner=tf_runner,
            ).to(torch.float32)  # [N, T, n_cb]
            ci_lp_sel = ci_lp_tok.index_select(2, sel)  # [N, T, len(group_ci)]
            # Scatter selected ci slots into the full [N, T, K] tensor.
            tgt_idx = sel + 1  # absolute codebook indices in [1..K-1]
            # Use a one-hot scatter to avoid in-place indexed write.
            one_hot = torch.zeros((len(group_ci), K), device=device, dtype=torch.float32)
            one_hot.scatter_(1, tgt_idx.unsqueeze(1), 1.0)  # [G, K] — safe: on a local float32 leaf
            # ci_lp_sel: [N, T, G], one_hot: [G, K] → contrib: [N, T, K]
            contrib = torch.einsum("ntg,gk->ntk", ci_lp_sel, one_hot)
            acc = contrib if acc is None else acc + contrib

    return acc if acc is not None else zeros


def masked_token_kl_from_logits(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    response_mask_2d: torch.Tensor,
    valid_mask: torch.Tensor = None,
    reduction: str = "mean",   # "mean" or "sum"
):
    """
    policy_logits: [N,T,V] or [N,T,K,V]
    ref_logits:    same shape
    response_mask_2d: [N,T] bool (True means response region)
    valid_mask: [N,T] or broadcastable to policy_logits[:-1] (True means count)
    Returns:
      - kl_per_seq: [N]   (sequence KL aggregated over response tokens)
      - kl_mean: scalar
    """
    # logp_ref
    logp_ref = torch.log_softmax(ref_logits.float(), dim=-1)
    p_pol = torch.softmax(policy_logits.float(), dim=-1)
    logp_pol = torch.log_softmax(policy_logits.float(), dim=-1)

    # KL per position: sum_v p_pol(v) * (logp_pol(v) - logp_ref(v))
    kl_pos = (p_pol * (logp_pol - logp_ref)).sum(dim=-1)  # -> [N,T] or [N,T,K]

    # build mask to kl_pos shape
    m = response_mask_2d.to(kl_pos.device)
    while m.dim() < kl_pos.dim():
        m = m.unsqueeze(-1)  # [N,T,1] to match [N,T,K] if needed

    if valid_mask is not None:
        vm = valid_mask.to(kl_pos.device)
        while vm.dim() < kl_pos.dim():
            vm = vm.unsqueeze(-1)
        m = m & vm

    kl_pos = kl_pos.masked_fill(~m, 0.0)

    # aggregate
    reduce_dims = tuple(range(1, kl_pos.dim()))  # sum over T (and K if exists)
    kl_sum = kl_pos.sum(dim=reduce_dims)         # [N]

    if reduction == "mean":
        denom = m.float().sum(dim=reduce_dims).clamp_min(1.0)
        kl_seq = kl_sum / denom
    else:
        kl_seq = kl_sum

    return kl_seq, kl_seq.mean()

def trim_response_mask_by_eos(response_mask_2d: torch.Tensor, eos_frame_mask: torch.Tensor) -> torch.Tensor:
    """
    response_mask_2d: [N, T] bool
    eos_frame_mask:   [N, T] bool (True where this time-step is EOS frame)
    “ EOS ” response mask  False EOS 
    """
    assert response_mask_2d.dim() == 2 and eos_frame_mask.dim() == 2
    N, T = response_mask_2d.shape
    device = response_mask_2d.device

    has_eos = eos_frame_mask.any(dim=1)  # [N]
    first_eos = torch.where(
        has_eos,
        eos_frame_mask.long().argmax(dim=1),
        torch.full((N,), T, device=device, dtype=torch.long),
    )  # [N]

    t = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
    keep = t <= first_eos.unsqueeze(1)  # [N, T]
    return response_mask_2d & keep


class LogMelL1Reward(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        win_length: int = None,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = None,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.eps = eps
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length or n_fft,
            f_min=f_min,
            f_max=f_max or sample_rate / 2,
            n_mels=n_mels,
            power=2.0,
            normalized=False,
            center=True,
            pad_mode="reflect",
        )

    @torch.no_grad()
    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor, lengths: torch.Tensor = None):
        if pred_wav.size(1) != gt_wav.size(1):
            T = min(pred_wav.size(1), gt_wav.size(1))
            pred_wav = pred_wav[:, :T]
            gt_wav = gt_wav[:, :T]
            if lengths is not None:
                lengths = torch.clamp(lengths, max=T)

        Mp = self.mel(pred_wav)
        Mg = self.mel(gt_wav)

        Mp = torch.log(Mp + self.eps)
        Mg = torch.log(Mg + self.eps)

        diff = (Mp - Mg).abs()

        if lengths is not None:
            B, _, Fm = diff.shape
            T = pred_wav.shape[1]
            valid_frames = torch.clamp((lengths.float() / T * Fm).long(), min=1, max=Fm)
            frame_mask = torch.arange(Fm, device=diff.device)[None, :] < valid_frames[:, None]
            frame_mask = frame_mask[:, None, :].to(diff.dtype)
            diff = diff * frame_mask
            denom = frame_mask.sum(dim=(1, 2)).clamp_min(1.0) * diff.shape[1]
            loss = diff.sum(dim=(1, 2)) / denom
        else:
            loss = diff.mean(dim=(1, 2))

        return loss

class MERTPerceptualReward(nn.Module):
    """
    MERT perceptual distance (LPIPS-like):
      - resample to MERT's expected sampling_rate
      - optional random crop within valid length
      - use hidden_states from selected layers
      - cosine or l2 distance, weighted sum
    forward() returns distance vector [N]; reward = -distance
    """

    def __init__(
        self,
        mert_name: str = "m-a-p/MERT-v1-95M",
        crop_seconds: float = 5.0,
        layers: Tuple[int, ...] = (2, 4, 6, 8),
        layer_weights: Tuple[float, ...] = (0.4, 0.3, 0.2, 0.1),
        distance: str = "cosine",  # "cosine" or "l2"
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        assert len(layers) == len(layer_weights)

        self.layers = tuple(int(x) for x in layers)
        self.layer_weights = tuple(float(x) for x in layer_weights)
        self.distance = str(distance)
        self.crop_seconds = float(crop_seconds)

        self.model = AutoModel.from_pretrained(mert_name, trust_remote_code=True)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(mert_name, trust_remote_code=True)
        self.target_sr = int(self.processor.sampling_rate)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.device = torch.device(device)
        self.model.to(self.device, dtype=dtype)

    @torch.no_grad()
    def _mono_and_clamp(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        elif wav.dim() == 3:
            wav = wav.mean(dim=1)
        elif wav.dim() > 3:
            wav = wav.view(wav.shape[0], -1)
        return torch.clamp(wav, -1.0, 1.0)

    @torch.no_grad()
    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.target_sr:
            return wav
        return torchaudio.functional.resample(wav, sr, self.target_sr)

    @torch.no_grad()
    def _distance_vec(
        self,
        f_pred: Dict[int, torch.Tensor],
        f_gt: Dict[int, torch.Tensor],
        frame_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dist = None
        for l, w in zip(self.layers, self.layer_weights):
            a = f_pred[l].float()
            b = f_gt[l].float()
            min_frames = min(a.shape[1], b.shape[1])
            a = a[:, :min_frames, :]
            b = b[:, :min_frames, :]

            if self.distance == "cosine":
                sim = F.cosine_similarity(a, b, dim=-1)
                if frame_lengths is not None:
                    valid = torch.clamp(frame_lengths, min=1, max=min_frames)
                    mask = (torch.arange(min_frames, device=a.device)[None, :] < valid[:, None]).to(sim.dtype)
                    denom = mask.sum(dim=-1).clamp_min(1.0)
                    d = 1.0 - (sim * mask).sum(dim=-1) / denom
                else:
                    d = 1.0 - sim.mean(dim=-1)
            else:
                diff = (a - b).pow(2).mean(dim=-1)
                if frame_lengths is not None:
                    valid = torch.clamp(frame_lengths, min=1, max=min_frames)
                    mask = (torch.arange(min_frames, device=a.device)[None, :] < valid[:, None]).to(diff.dtype)
                    denom = mask.sum(dim=-1).clamp_min(1.0)
                    d = (diff * mask).sum(dim=-1) / denom
                else:
                    d = diff.mean(dim=-1)

            dist = d * w if dist is None else dist + d * w
        return dist

    @torch.no_grad()
    def forward(
        self,
        pred_wav: torch.Tensor,
        gt_wav: torch.Tensor,
        sample_rate: int,
        lengths: Optional[torch.Tensor] = None,
        starts: Optional[torch.Tensor] = None,   # NEW: [N] start index in samples @ target_sr
    ) -> torch.Tensor:
        pred = self._mono_and_clamp(pred_wav).to(self.device, dtype=torch.float32)
        gt   = self._mono_and_clamp(gt_wav).to(self.device, dtype=torch.float32)

        pred = self._resample(pred, int(sample_rate))
        gt   = self._resample(gt, int(sample_rate))

        T = min(pred.shape[1], gt.shape[1])
        pred = pred[:, :T]
        gt   = gt[:, :T]

        if lengths is not None:
            lengths = lengths.to(device=pred.device, dtype=torch.long)
            lengths_t = torch.floor(lengths.float() * self.target_sr / sample_rate).long()
            lengths_t = torch.clamp(lengths_t, min=1, max=T)
        else:
            lengths_t = torch.full((pred.shape[0],), T, device=pred.device, dtype=torch.long)

        crop_len = int(self.crop_seconds * self.target_sr) if self.crop_seconds > 0 else 0
        if crop_len <= 0:
            crop_len = int(lengths_t.max().item())
        crop_len = max(1, crop_len)

        N = pred.shape[0]

        # NEW: use provided starts (aligned across G), else random per-sample
        if starts is None:
            starts = torch.zeros((N,), device=pred.device, dtype=torch.long)
            for i in range(N):
                Li = int(lengths_t[i].item())
                ci = min(Li, crop_len)
                if Li <= ci:
                    s = 0
                else:
                    s = int(torch.randint(0, Li - ci + 1, (1,), device=pred.device).item())
                starts[i] = s
        else:
            starts = starts.to(device=pred.device, dtype=torch.long).clamp_min(0)

        # Build list-of-1D for processor (official-style)
        pred_list, gt_list = [], []
        for i in range(N):
            Li = int(lengths_t[i].item())
            ci = min(Li, crop_len)
            s  = int(starts[i].item())
            s  = max(0, min(s, max(0, Li - ci)))
            pred_list.append(pred[i, s:s+ci].detach().cpu().numpy())
            gt_list.append(gt[i,   s:s+ci].detach().cpu().numpy())

        inputs    = self.processor(pred_list, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
        inputs_gt = self.processor(gt_list,   sampling_rate=self.target_sr, return_tensors="pt", padding=True)

        input_values    = inputs["input_values"].to(self.device)
        input_values_gt = inputs_gt["input_values"].to(self.device)

        attn    = inputs.get("attention_mask", None)
        attn_gt = inputs_gt.get("attention_mask", None)
        if attn is not None:    attn = attn.to(self.device)
        if attn_gt is not None: attn_gt = attn_gt.to(self.device)

        model_dtype = next(self.model.parameters()).dtype
        input_values    = input_values.to(dtype=model_dtype)
        input_values_gt = input_values_gt.to(dtype=model_dtype)

        out_gt = self.model(input_values_gt, attention_mask=attn_gt, output_hidden_states=True)
        out_pr = self.model(input_values,    attention_mask=attn,    output_hidden_states=True)

        hs_gt = out_gt.hidden_states
        hs_pr = out_pr.hidden_states

        # === IMPORTANT: mask out padding frames when computing distance ===
        # simplest: convert attention_mask (samples) to feature frames via model's helper if available
        frame_mask = None
        if attn is not None and hasattr(self.model, "_get_feat_extract_output_lengths"):
            # lengths in samples (after processor padding) -> frames
            sample_lengths = attn.sum(dim=1).to(torch.long)  # [N]
            frame_lengths  = self.model._get_feat_extract_output_lengths(sample_lengths)  # [N]
            # build frame mask later inside _distance_vec using frame_lengths
        else:
            frame_lengths = None

        f_gt = {l: hs_gt[l] for l in self.layers}
        f_pr = {l: hs_pr[l] for l in self.layers}

        dist = self._distance_vec(f_pr, f_gt, frame_lengths=frame_lengths)
        return dist.to(torch.float32)
# ============================================================================
# GRPO Specific Functions
# ============================================================================

def calculate_GRPO_loss(
    policy_logprobs,
    rewards,
    token_kl,
    beta=0.1
):
    mean_rewards = rewards.mean(dim=-1, keepdim=True)
    std_rewards = rewards.std(dim=-1, keepdim=True, unbiased=False)
    advantages = (rewards - mean_rewards) / (std_rewards + 1e-4)

    per_sample_loss = -1 * (advantages * policy_logprobs - beta * token_kl)
    loss = per_sample_loss.mean()

    return loss, advantages.mean(), token_kl.mean()

def compute_rewards(
    generated_seqs,            # [B*G, T, C]
    prompt_lengths,            # [B]
    args,
    codec,
    reward_fn,
    gt_tokens_btc,             # [B*G, T, C] or [B, T, C]
    example_ids=None,
    debug=False,
    group_indices: Optional[List[int]] = None,
):
    device = generated_seqs.device
    sr = int(getattr(args, "sample_rate", 48000))
    B = prompt_lengths.shape[0]
    N = generated_seqs.shape[0]
    G = N // B

    detok_indices = None
    if group_indices:
        max_idx = max(int(i) for i in group_indices)
        max_idx = min(max_idx, int(args.parallel_number - 2))  # K = parallel_number - 1
        if max_idx >= 0:
            detok_indices = list(range(max_idx + 1))

    prompt_len_expand = prompt_lengths.repeat_interleave(G, dim=0).to(device)

    pred_wav, pred_wav_lens = codec.detok_from_btc(
        tokens_btc=generated_seqs,
        prompt_lengths=prompt_len_expand,
        pad_token=args.pad_token,
        trim_eos=True,
        codebook_indices=detok_indices,
    )

    if gt_tokens_btc is None:
        raise RuntimeError("gt_tokens_btc is required for aligned GT detok")
    if gt_tokens_btc.shape[0] == B and G > 1:
        gt_tokens_btc = gt_tokens_btc.repeat_interleave(G, dim=0)
    gt_tokens_btc = gt_tokens_btc.to(device)
    if gt_tokens_btc.shape[0] != N:
        raise RuntimeError(
            f"gt_tokens_btc shape {tuple(gt_tokens_btc.shape)} != N={N} (B={B}, G={G})"
        )

    gt_wav, gt_wav_lens = codec.detok_from_btc(
        tokens_btc=gt_tokens_btc,
        prompt_lengths=prompt_len_expand,
        pad_token=args.pad_token,
        trim_eos=True,
        codebook_indices=detok_indices,
    )

    if not torch.isfinite(pred_wav).all():
        logging.error("[NaN] pred_wav has nan/inf")
        raise RuntimeError("NaN in pred_wav")
    if not torch.isfinite(gt_wav).all():
        logging.error("[NaN] gt_wav has nan/inf")
        raise RuntimeError("NaN in gt_wav")

    if pred_wav.size(1) != gt_wav.size(1):
        T = min(pred_wav.size(1), gt_wav.size(1))
        pred_wav = pred_wav[:, :T]
        gt_wav = gt_wav[:, :T]
        pred_wav_lens = torch.clamp(pred_wav_lens, max=T)
        gt_wav_lens = torch.clamp(gt_wav_lens, max=T)

    lens = torch.minimum(pred_wav_lens, gt_wav_lens)

    # ---------------------------
    # A) logmel reward
    # ---------------------------
    with torch.no_grad():
        loss_vec = reward_fn(pred_wav, gt_wav, lengths=lens)  # [N]
        if not torch.isfinite(loss_vec).all():
            bad = torch.where(~torch.isfinite(loss_vec))[0]
            logging.error(
                f"[NaN] loss_vec has nan/inf, idx={bad[:10].tolist()} "
                f"min={loss_vec.min().item()} max={loss_vec.max().item()}"
            )
            raise RuntimeError("NaN in reward loss_vec")

        r_logmel = -loss_vec.to(torch.float32)  # [N]

    # ---------------------------
    # B) MERT reward
    # ---------------------------
    w_mert_check = float(getattr(args, "w_mert", 0.0))

    if w_mert_check > 0:
        if getattr(args, "_mert_reward", None) is None:
            raise RuntimeError("MERT reward not initialized. Please set args._mert_reward before training.")

        # ---- build group-aligned crop starts (in samples@target_sr) ----
        mert = args._mert_reward
        crop_len = int(getattr(args, "mert_crop_seconds", 8.0) * mert.target_sr)
        crop_len = max(1, crop_len)

        # lengths is in original sr; mert.forward will convert internally,
        # but we need starts in mert.target_sr domain, so approximate here:
        lens_t = torch.floor(lens.float() * mert.target_sr / sr).long()  # [B*G]
        lens_t = torch.clamp(lens_t, min=1)

        # reshape to [B, G]
        lens_t_bg = lens_t.view(B, G)

        # pick one start per B, synchronized across all ranks
        min_len_b = lens_t_bg.min(dim=1).values  # [B]
        if dist.is_initialized():
            dist.all_reduce(min_len_b, op=dist.ReduceOp.MIN)

        starts_b = torch.zeros((B,), device=device, dtype=torch.long)
        if not dist.is_initialized() or dist.get_rank() == 0:
            for i in range(B):
                Li = int(min_len_b[i].item())
                ci = min(Li, crop_len)
                if getattr(args, "mert_fixed_start", False) or Li <= ci:
                    s = 0
                else:
                    s = int(torch.randint(0, Li - ci + 1, (1,), device=device).item())
                starts_b[i] = s

        if dist.is_initialized():
            dist.broadcast(starts_b, src=0)

        # expand to [B*G]
        starts_bg = starts_b.repeat_interleave(G, dim=0)  # [B*G]

        mert_loss_vec = args._mert_reward(
            pred_wav=pred_wav,
            gt_wav=gt_wav,
            sample_rate=sr,
            lengths=lens,
            starts=starts_bg,     # NEW
        )  # [N]
        r_mert = -mert_loss_vec
    else:
        r_mert = torch.zeros_like(r_logmel)

    # ---------------------------
    # C) weighted sum
    # ---------------------------
    w_logmel = float(getattr(args, "w_logmel", 0.0))
    w_mert = float(getattr(args, "w_mert",1.0))

    rewards = w_logmel * r_logmel + w_mert * r_mert  # [N]

    # ---------------------------
    # store for outer logging
    # ---------------------------
    args._last_r_logmel = r_logmel.detach()
    args._last_r_mert = r_mert.detach()
    args._last_r_total = rewards.detach()

    # ---------------------------
    # debug logs
    # ---------------------------
    if debug:
        logging.info(
            "[Reward Debug] "
            f"logmel_loss mean={loss_vec.mean().item():.4f} "
            f"r_logmel mean={r_logmel.mean().item():.4f} std={r_logmel.std(unbiased=False).item():.4f} | "
            f"r_mert mean={r_mert.mean().item():.4f} std={r_mert.std(unbiased=False).item():.4f} | "
            f"r_total mean={rewards.mean().item():.4f} std={rewards.std(unbiased=False).item():.4f}"
        )

    return rewards.to(device=device, dtype=torch.float32)

# ============================================================================
# Optimizer, Scheduler, FSDP Setup
# ============================================================================

def creat_optimizer_by_name(model, weight_decay, learning_rate, betas, global_rank, logger):
    all_param_dict = {pn: p for pn, p in model.named_parameters()}
    param_dict = {pn: p for pn, p in all_param_dict.items() if p.requires_grad}
    decay_params = [p for n, p in param_dict.items() if 'norm' not in n]
    nodecay_params = [p for n, p in param_dict.items() if 'norm' in n]
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if fused_available else dict()
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    return optimizer


def get_cosine_scheduler(optimizer, num_training_steps, num_cycles=0.5, last_epoch=-1, base_lr=1e-4, end_lr=0.0):
    num_warmup_steps = int(num_training_steps * 0.03)

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        ratio = max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
        return (end_lr + (base_lr - end_lr) * ratio) / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def setup_fsdp_sync(model: nn.Module, args: argparse.Namespace, device) -> FSDP:
    target_module_instances = model.get_fsdp_wrap_module_list()
    target_module_types = tuple(set(type(m) for m in target_module_instances))
    auto_wrap_policy = functools.partial(
        lambda_auto_wrap_policy,
        lambda_fn=lambda m: isinstance(m, target_module_types),
    )

    from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper, CheckpointImpl, apply_activation_checkpointing,
    )

    def _should_ckpt(submodule: nn.Module) -> bool:
        # Broaden coverage: include target types and larger "block-like" modules,
        # while skipping tiny/leaf modules that add overhead.
        if submodule is model:
            return False
        name = submodule.__class__.__name__
        if any(k in name for k in ("Norm", "Embedding", "Dropout")):
            return False
        num_params = sum(p.numel() for p in submodule.parameters())
        is_big = num_params >= 200_000
        is_blockish = any(k in name for k in ("Block", "Layer", "Transformer"))
        return isinstance(submodule, target_module_types) or (is_big and is_blockish)

    check_fn = _should_ckpt
    non_reentrant_wrapper = functools.partial(
        checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=check_fn)

    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        device_id=device,
        sharding_strategy={"fsdp": ShardingStrategy.FULL_SHARD}.get(args.data_parallel, ShardingStrategy.FULL_SHARD),
        mixed_precision=MixedPrecision(
            param_dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(args.mixed_precision, torch.bfloat16),
            reduce_dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(args.grad_precision or args.mixed_precision, torch.bfloat16),
        ),
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=False),
    )
    torch.cuda.synchronize()
    return model


# ============================================================================
# Main Training Functions
# ============================================================================

def main():
    dist.init_process_group(backend="nccl", init_method="env://")
    rank, local_rank, world_size = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    args = get_args()
    args.local_rank = local_rank
    args.rank = rank

    if not hasattr(args, 'num_generations'): args.num_generations = 4
    if not hasattr(args, 'grpo_beta'): args.grpo_beta = 0.04
    if not hasattr(args, 'grpo_max_new_tokens'): args.grpo_max_new_tokens = 128
    if (
        hasattr(args, "audio_card")
        and hasattr(args, "pad_token")
        and hasattr(args, "semantic_eos")
        and args.audio_card is not None
    ):
        if args.audio_card <= args.semantic_eos:
            raise ValueError(
                f"audio_card ({args.audio_card}) must be > semantic_eos ({args.semantic_eos})"
            )
        if args.pad_token != args.audio_card - 2 or args.semantic_eos != args.audio_card - 1:
            _log_rank0(
                "[WARN] audio_card/pad/eos not aligned: "
                f"audio_card={args.audio_card} pad_token={args.pad_token} semantic_eos={args.semantic_eos}"
            )

    if rank == 0:
        os.makedirs(args.exp_dir, exist_ok=True)
        os.makedirs(args.exp_dir + '/logs', exist_ok=True)
    dist.barrier()

    log_file = args.exp_dir + '/logs/RANK.log'
    setup_logging(rank, world_size, log_file)

    # ✅ NEW: init swanlab + attach handler (keep local logs)
    init_swanlab_and_attach_logger(args)

    writer = SummaryWriter(log_dir=os.path.join(args.exp_dir, 'tensorboard_logs')) if rank == 0 else None

    if args.seed is not None: seed_everything(args.seed)
    torch.manual_seed(1337 + args.seed if args.seed else 1337)

    _log_rank0(
        "[INIT] "
        f"world_size={world_size} local_rank={local_rank} device={device} "
        f"seed={args.seed} mixed_precision={getattr(args, 'mixed_precision', None)} "
        f"grad_precision={getattr(args, 'grad_precision', None)} data_parallel={getattr(args, 'data_parallel', None)}"
    )
    _log_rank0(
        "[INIT] "
        f"grad_accum={getattr(args, 'grad_accum', None)} batch_scale={getattr(args, 'batch_scale', None)} "
        f"parallel_number={getattr(args, 'parallel_number', None)} num_generations={getattr(args, 'num_generations', None)} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} tf32_cudnn={torch.backends.cudnn.allow_tf32}"
    )

    config = ModelArgs(
        backbone_flavor=args.backbone_flavor,
        decoder_flavor=args.decoder_flavor,
        text_vocab_size=128_256,
        audio_vocab_size=args.audio_card,
        audio_num_codebooks=args.parallel_number - 1,
        cfg_dropout_prob=args.cfg_dropout_prob,
    )

    logging.info("Initializing models...")
    model = Model(config).to(device=device, dtype=torch.bfloat16)
    ref_model = Model(config).to(device=device, dtype=torch.bfloat16)

    audio_tokenizer_msg = (
        "[AUDIO_TOKENIZER] "
        f"path={getattr(args, 'audio_tokenizer_path', None)} "
        f"version={getattr(args, 'audio_tokenizer_version', None)} "
        f"semantic_eos={getattr(args, 'semantic_eos', None)} "
        f"parallel_number={getattr(args, 'parallel_number', None)}"
    )
    _log_rank0(audio_tokenizer_msg)

    codec = AudioCodecAdapter(
        audio_tokenizer_path=args.audio_tokenizer_path,
        audio_tokenizer_version=args.audio_tokenizer_version,
        device=device,
        semantic_eos=args.semantic_eos,
        audio_num_codebooks=args.parallel_number - 1,
        debug=bool(getattr(args, "debug_detok", False)),
    )

    train_iter = get_data_iterator_tokenizer_vocabulary(
        args=args,
        # train_jsons=find_data_jsons(args.train_data_jsons),
        train_jsons=find_data_jsons(args.train_data_jsons, rank=0, world_size=1),
        batch_scale=args.batch_scale,
        minibatch_debug=args.minibatch_debug,
        max_length=args.max_length,
        min_length=args.min_length,
        n_worker=args.n_worker,
        seed=args.seed,
        parallel_number=args.parallel_number,
        text_empty_token=0,
        semantic_empty_token=0,
        semantic_pad_token=args.pad_token,
        semantic_eos=args.semantic_eos,
        text_pad_token=args.text_pad_token,
        is_train=True
    )

    if rank == 0:
        logging.info(
            "[DATA] "
            f"train_iter_len={len(train_iter)} n_worker={args.n_worker} "
            f"max_length={args.max_length} min_length={args.min_length} "
            f"batch_scale={args.batch_scale}"
        )

    if rank == 0:
        with open(args.exp_dir + "/config.yaml", "w", encoding="utf-8") as f:
            yaml_no_alias_safe_dump(vars(args), f, indent=4, sort_keys=False)

    logging.info("Wrapping models with FSDP...")
    model = setup_fsdp_sync(model, args, device)
    ref_model = setup_fsdp_sync(ref_model, args, device)

    if rank == 0:
        try:
            model_param_dtype = next(model.parameters()).dtype
        except StopIteration:
            model_param_dtype = None
        logging.info(f"[FSDP] model_param_dtype={model_param_dtype} {_cuda_mem_info()}")

    optimizer = creat_optimizer_by_name(model, args.weight_decay, args.learning_rate, (args.beta1, args.beta2), rank, logging)
    total_train_steps = math.ceil(args.n_epoch * len(train_iter) / args.grad_accum)
    scheduler = get_cosine_scheduler(optimizer, total_train_steps, base_lr=args.learning_rate) if args.schedule == 'cosine' else None

    reporter = Reporter()
    maybe_resume_checkpoint(args, model, optimizer, scheduler, reporter, train_iter)

    try:
        monitor_group_spec = getattr(args, "gradmon_rvq_groups", None) or getattr(args, "layer_groups", None)
        monitor_rvq_groups = _build_layer_groups(
            K=int(args.parallel_number - 1),
            group_spec=monitor_group_spec,
        )
    except Exception:
        monitor_rvq_groups = []

    grad_monitor = GradMonitor(
        model=model,
        patterns=getattr(args, "gradmon_layer_patterns", "audio_head,codebook,rvq,quant"),
        save_dir=os.path.join(args.exp_dir, "gradmon"),
        interval=getattr(args, "gradmon_interval", 4),
        heatmap_max_layers=getattr(args, "gradmon_heatmap_layers", 8),
        enable=getattr(args, "gradmon_enable", True),
        rank=rank,
        debug=bool(getattr(args, "gradmon_debug", getattr(args, "debug", False))),
        save_cos=bool(getattr(args, "gradmon_save_cos", False)),
        mode=getattr(args, "gradmon_mode", "async"),
        async_queue_size=getattr(args, "gradmon_async_queue_size", 8),
        max_entries_per_step=getattr(args, "gradmon_max_entries_per_step", 0),
        sample_elems_per_tensor=getattr(args, "gradmon_sample_elems_per_tensor", 0),
        cos_max_elems_per_layer=getattr(args, "gradmon_cos_max_elems_per_layer", 131072),
        save_extra_metrics=bool(getattr(args, "gradmon_save_extra_metrics", True)),
        rvq_groups=monitor_rvq_groups,
    )
    strict_probe = None

    logging.info("Syncing ref model weights...")
    with torch.no_grad():
        for policy_param, ref_param in zip(model.parameters(), ref_model.parameters()):
            ref_param.copy_(policy_param)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    dist.barrier()

    start_epoch = reporter.get_epoch() + 1
    logging.info("GRPO Training start...")

    for ep in range(start_epoch, args.n_epoch + 1):
        reporter.set_epoch(ep)
        with reporter.observe("train") as sub_reporter:
            train_one_epoch_grpo(
                args=args, epoch=ep, model=model, ref_model=ref_model,
                train_dl=train_iter, optimizer=optimizer, scheduler=scheduler,
                sub_reporter=sub_reporter, parent_reporter=reporter,
                writer=writer, device=device, codec=codec,
                grad_monitor=grad_monitor, strict_probe=strict_probe,
            )
        train_iter.sampler.refresh()
        logging.info(reporter.log_message())

        if args.n_epoch > 10:
            if ep % 10 == 0 or ep <= 5:
                save_checkpoint(args.exp_dir + f"/ep{ep}.checkpoint", model, optimizer, scheduler, reporter)
        else:
            save_checkpoint(args.exp_dir + f"/ep{ep}.checkpoint", model, optimizer, scheduler, reporter)

    if rank == 0 and writer is not None:
        writer.close()
    if grad_monitor is not None:
        grad_monitor.close()

    # ✅ finish swanlab on rank0
    if _is_rank0() and _SWANLAB_AVAILABLE:
        try:
            swanlab.finish()
        except Exception:
            pass

def train_one_epoch_grpo(
    args, epoch, model, ref_model, train_dl, optimizer, scheduler,
    sub_reporter, parent_reporter, writer, device, codec, grad_monitor, strict_probe=None
):
    model.train()
    ref_model.eval()
    optimizer.zero_grad()
    global_step = 0
    optimizer_step = 0

    logmel_reward = LogMelL1Reward(
        sample_rate=getattr(args, "sample_rate", 48000),
        n_fft=getattr(args, "n_fft", 1024),
        hop_length=getattr(args, "hop_length", 256),
        win_length=getattr(args, "win_length", 1024),
        n_mels=getattr(args, "n_mels", 80),
        f_min=getattr(args, "f_min", 0.0),
        f_max=getattr(args, "f_max", 24000),
        eps=getattr(args, "mel_eps", 1e-5),
    ).to(device)
    logmel_reward.eval()

    # === NEW: per-step reward evaluators (init once per PROCESS) ===
    if not hasattr(args, "_reward_eval_inited"):
        args._reward_eval_inited = True
        try:
            mert_dtype = torch.float16
            mp = getattr(args, "mixed_precision", None)
            if mp in ("bf16", "bfloat16"):
                mert_dtype = torch.bfloat16
            elif mp in ("fp32",):
                mert_dtype = torch.float32

            args._mert_reward = MERTPerceptualReward(
                mert_name=getattr(
                    args,
                    "mert_name",
                    "m-a-p/MERT-v1-330M",
                ),
                crop_seconds=float(getattr(args, "mert_crop_seconds", 8.0)),
                layers=tuple(getattr(args, "mert_layers", (2, 4, 6, 8))),
                layer_weights=tuple(getattr(args, "mert_layer_weights", (0.25, 0.25, 0.25, 0.25))),
                distance=getattr(args, "mert_distance", "cosine"),
                device=device,
                dtype=mert_dtype,
            )
            logging.info("[REWARD][MERT] MERT perceptual reward enabled.")
        except Exception as e:
            args._mert_reward = None
            logging.warning(f"[REWARD][MERT] disabled: init failed: {e}")

    G_global = int(args.num_generations)

    tf_runner = TFRunner(
        model=model,
        K_audio=args.parallel_number - 1,
        pad_token=args.pad_token,
        semantic_eos=args.semantic_eos,
        text_pad_token=args.text_pad_token,
        audio_vocab_size=args.audio_card,
    )
    ref_tf_runner = TFRunner(
        model=ref_model,
        K_audio=args.parallel_number - 1,
        pad_token=args.pad_token,
        semantic_eos=args.semantic_eos,
        text_pad_token=args.text_pad_token,
        audio_vocab_size=args.audio_card,
    )
    layer_groups = _build_layer_groups(
        K=int(args.parallel_number - 1),
        group_spec=getattr(args, "layer_groups", None),
    )
    flat_groups = [i for g in layer_groups for i in g]
    if sorted(flat_groups) != list(range(int(args.parallel_number - 1))):
        raise ValueError(f"layer_groups does not cover [0..K-1]: {layer_groups}")

    debug_freq = 5

    for b_idx, batch in enumerate(sub_reporter.measure_iter_time(train_dl, "iter_time"), 1):
        global_step += 1
        global_step_among_all = (epoch - 1) * len(train_dl) + b_idx

        (winner_seqs, winner_masks, _, _, continuous_segments, example_ids, _,
         winner_starts, _, winner_prompt_lengths, _, gt_tokens, gt_token_lens) = batch

        winner_seqs = winner_seqs.to(device)
        winner_masks = winner_masks.to(device)
        continuous_segments = continuous_segments.to(device)
        winner_starts = winner_starts.to(device)
        winner_prompt_lengths = winner_prompt_lengths.to(device)

        gt_tokens = gt_tokens.to(device) if gt_tokens is not None else None
        gt_token_lens = gt_token_lens.to(device) if gt_token_lens is not None else None

        K = args.parallel_number - 1
        logging.info(f"[DBG][DETOK IN] winner_seqs BTC={winner_seqs.shape} "
                     f"prompt_len stats min={winner_prompt_lengths.min().item()} "
                     f"max={winner_prompt_lengths.max().item()}")

        resp_lens = winner_seqs.shape[1] - winner_prompt_lengths
        logging.info(f"[DBG][DETOK IN] resp_len stats min={resp_lens.min().item()} "
                     f"max={resp_lens.max().item()} mean={resp_lens.float().mean().item():.2f}")

        for i in range(min(2, winner_seqs.shape[0])):
            p = int(winner_prompt_lengths[i].item())
            resp = winner_seqs[i, p:, :K]
            pad_frame_mask = torch.all(resp == args.pad_token, dim=-1)
            eos_frame_mask = torch.any(resp == args.semantic_eos, dim=-1)
            pad_frame_ratio = pad_frame_mask.float().mean().item()
            eos_frame_ratio = eos_frame_mask.float().mean().item()
            pad_frame_count = int(pad_frame_mask.sum().item())
            eos_frame_count = int(eos_frame_mask.sum().item())
            eos_count = int((resp == args.semantic_eos).sum().item())
            pad_count = int((resp == args.pad_token).sum().item())
            resp_min = int(resp.min().item()) if resp.numel() > 0 else None
            resp_max = int(resp.max().item()) if resp.numel() > 0 else None
            over_vocab = False
            if hasattr(args, "audio_card") and args.audio_card is not None and resp.numel() > 0:
                over_vocab = bool((resp >= int(args.audio_card)).any().item())
            logging.info(f"[DBG][DETOK IN] sample{i}: resp_T={resp.shape[0]} "
                         f"pad_frame_ratio={pad_frame_ratio:.6f} eos_frame_ratio={eos_frame_ratio:.6f} "
                         f"pad_frame_count={pad_frame_count} eos_frame_count={eos_frame_count} "
                         f"pad_count={pad_count} eos_count={eos_count} "
                         f"resp_min={resp_min} resp_max={resp_max} over_vocab={over_vocab}")

        max_p_len = int(winner_prompt_lengths.max().item())
        T_full = min(
            winner_seqs.shape[1],
            max_p_len + int(args.grpo_max_new_tokens) + 1,
        )

        winner_wav, winner_wav_lens = codec.detok_from_btc(
            tokens_btc=winner_seqs[:, :T_full, :],
            prompt_lengths=winner_prompt_lengths,
            pad_token=args.pad_token,
            trim_eos=True,
        )

        batch_size = winner_seqs.shape[0]
        do_debug = (b_idx == 1) or (b_idx % debug_freq == 0)  # ✅ MIN MOD: prevent log spam

        W = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        if W > G_global:
            raise RuntimeError(
                f"[GPAR] world_size ({W}) must be <= G_global ({G_global}) to avoid deadlock"
            )

        G_local = (G_global + W - 1) // W
        g_start = rank * G_local
        g_end = min(G_global, (rank + 1) * G_local)
        G_eff = max(0, g_end - g_start)
        if dist.is_initialized() and G_eff <= 0:
            raise RuntimeError(
                f"[GPAR] rank {rank} has G_eff=0. Ensure world_size <= num_generations or adjust sharding."
            )

        seed_base = int(getattr(args, "seed", 1234) or 1234)
        seed = seed_base + 100000 * int(epoch) + 1000 * int(b_idx) + int(rank)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        debug_sync = bool(getattr(args, "debug_sync", False))
        if debug_sync and dist.is_initialized():
            if b_idx == 1 or b_idx % getattr(args, "print_freq", 1) == 0:
                b_tensor = torch.tensor([batch_size], device=device, dtype=torch.int64)
                b_list = [torch.empty_like(b_tensor) for _ in range(W)]
                dist.all_gather(b_list, b_tensor)
                b_vals = [int(x.item()) for x in b_list]
                if len(set(b_vals)) != 1:
                    logging.error(f"[SYNC] batch_size mismatch across ranks: {b_vals}")
                    raise RuntimeError("batch_size mismatch across ranks; prompts not aligned")

                local_ids = list(example_ids[:3]) if example_ids is not None else []
                ids_gathered = [None for _ in range(W)]
                dist.all_gather_object(ids_gathered, local_ids)
                if _is_rank0():
                    logging.info(f"[SYNC] example_ids[:3] per rank: {ids_gathered}")

        if do_debug:
            logging.info(
                f"[GPAR] rank={rank}/{W} G_global={G_global} G_local={G_local} "
                f"G_eff={G_eff} shard=[{g_start},{g_end})"
            )
        if b_idx == 1 or b_idx % getattr(args, "print_freq", 1) == 0:
            logging.info(
                f"[GPAR][SHARD] epoch={epoch} batch={b_idx} rank={rank}/{W} "
                f"G_global={G_global} G_local={G_local} G_eff={G_eff} "
                f"shard=[{g_start},{g_end})"
            )

        sub_reporter.register({"batch_size": batch_size})
        if do_debug:
            logging.info(f"\n[DEBUG] === Epoch {epoch} Batch {b_idx} ===")
            logging.info(f"  Prompt Lengths (Avg): {winner_prompt_lengths.float().mean().item():.2f}")
            logging.info(
                "[STAGE][DATA] "
                f"{_tensor_info('winner_seqs', winner_seqs)} | "
                f"{_tensor_info('winner_masks', winner_masks)} | "
                f"{_tensor_info('winner_prompt_lengths', winner_prompt_lengths, with_stats=True)}"
            )
            logging.info(
                "[STAGE][DATA] "
                f"{_tensor_info('continuous_segments', continuous_segments)} | "
                f"{_tensor_info('winner_starts', winner_starts)} | "
                f"{_tensor_info('gt_tokens', gt_tokens)}"
            )
            logging.info(
                "[STAGE][DATA] "
                f"{_tensor_info('winner_wav', winner_wav)} | "
                f"{_tensor_info('winner_wav_lens', winner_wav_lens, with_stats=True)}"
            )

        with sub_reporter.measure_time("generation_time"):
            B = batch_size
            K = args.parallel_number - 1
            D = winner_seqs.shape[-1]
            bs_g = B * G_eff

            full_tokens = winner_seqs[:, :T_full, :].contiguous()
            full_masks  = winner_masks[:, :T_full, :].contiguous()

            if do_debug:
                logging.info(
                    "[STAGE][GEN] "
                    f"B={B} G_global={G_global} G_eff={G_eff} K={K} D={D} "
                    f"T_full={T_full} {_cuda_mem_info()}"
                )
                logging.info(
                    "[STAGE][GEN] "
                    f"{_tensor_info('full_tokens', full_tokens)} | {_tensor_info('full_masks', full_masks)}"
                )
            t_idx = torch.arange(1, T_full, device=device).view(1, -1)
            resp_mask_bt_base = (t_idx >= winner_prompt_lengths.view(-1, 1))

            was_training = model.training
            model.eval()

            group_samples = []
            for g_idx, group in enumerate(layer_groups):
                higher_idx = [i for gg in layer_groups[g_idx + 1:] for i in gg]

                hyb_tokens = full_tokens.clone()
                hyb_masks = full_masks.clone()
                if higher_idx:
                    hyb_masks[:, :, higher_idx] = 0

                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        tf_out_g = tf_runner.forward_parallel_tf(
                            full_tokens=hyb_tokens,
                            full_masks=hyb_masks,
                            continuous_segments=continuous_segments,
                            starts=winner_starts,
                            noise_ratio=float(getattr(args, "tf_noise_ratio", 0.0)),
                            noise_group_indices=None,
                            debug=False,
                        )
                tf_noisy_full = tf_out_g.get("noisy_full", None)
                if tf_noisy_full is None:
                    raise RuntimeError("tf_out_g missing noisy_full; update TFRunner.forward_parallel_tf")
                tf_noisy_mask = tf_out_g.get("noisy_mask", None)
                if tf_noisy_mask is None:
                    raise RuntimeError("tf_out_g missing noisy_mask; update TFRunner.forward_parallel_tf")

                samp = tf_runner.sample_from_tf_logits(
                    c0_logits=tf_out_g["c0_logits"],
                    ci_logits=tf_out_g["ci_logits"],
                    temperature=float(getattr(args, "temperature", 1.0)),
                    top_k=int(getattr(args, "top_k", 0)),
                    top_p=float(getattr(args, "top_p", 1.0)),
                    num_generations=G_eff,
                    response_mask=resp_mask_bt_base,
                    eos_token=int(args.semantic_eos),
                    trim_eos=True,
                    return_per_token=True,
                    group_indices=group,
                    noisy_full=tf_noisy_full,
                    noisy_mask=tf_noisy_mask,
                    continuous_segments=continuous_segments,
                    starts=winner_starts,
                    debug=do_debug and g_idx == 0,
                )
                tokens_audio = samp["tokens_audio"]
                old_logprob_tok = samp.get("old_logprob_tok", None)
                if old_logprob_tok is None:
                    old_logprob_tok = samp.get("old_token_logprobs", None)
                if old_logprob_tok is None:
                    raise RuntimeError("old_logprob_tok is missing from sampler output")
                response_mask_used = samp.get("response_mask", resp_mask_bt_base)

                generated_seqs = full_tokens.repeat_interleave(G_eff, dim=0)
                old_audio = generated_seqs[:, 1:, :K]
                group_cb_mask = torch.zeros((1, 1, K), device=device, dtype=torch.bool)
                group_cb_mask[:, :, group] = True
                replace_mask = response_mask_used.unsqueeze(-1) & group_cb_mask
                new_audio = torch.where(replace_mask, tokens_audio, old_audio)
                generated_seqs[:, 1:, :K] = new_audio

                group_samples.append(
                    {
                        "group": group,
                        "tokens_audio": tokens_audio,
                        "old_logprob_tok": old_logprob_tok,
                        "response_mask": response_mask_used,
                        "generated_seqs": generated_seqs,
                        "noisy_full": tf_noisy_full,
                        "noisy_mask": tf_noisy_mask,
                        # noise_mask_labels: [B, T-1, K] bool, positions where input was noised
                        "noise_mask_labels": tf_out_g.get("noise_mask_labels", None),
                    }
                )

            if was_training:
                model.train()

        if group_samples:
            T_total = group_samples[0]["generated_seqs"].shape[1]
            if do_debug:
                avg_new_tokens = T_total - int(winner_prompt_lengths.max().item())
                logging.info(f"  Generated Seq Len (Max): {T_total}")
                logging.info(f"  New Tokens Generated (Approx Avg): {avg_new_tokens}")
                sample_gen = group_samples[0]["generated_seqs"][0, int(winner_prompt_lengths.max().item()):, 0]
                logging.info(f"  Sample Gen C0 (First 20): {sample_gen[:20].tolist()}")

        if b_idx == 1 or b_idx % getattr(args, "print_freq", 1) == 0:
            if group_samples:
                s0 = group_samples[0]
                logging.info(
                    "[GPAR][SHAPES] "
                    f"tokens_audio={tuple(s0['tokens_audio'].shape)} "
                    f"generated_seqs={tuple(s0['generated_seqs'].shape)} "
                    f"old_logprob_tok={tuple(s0['old_logprob_tok'].shape)} "
                    f"response_mask_2d={tuple(s0['response_mask'].shape)}"
                )

        if do_debug and group_samples:
            response_mask_2d = group_samples[0]["response_mask"]
            tokens_audio = group_samples[0]["tokens_audio"]
            logging.info(
                "[STAGE][MASK] "
                f"{_tensor_info('response_mask_2d', response_mask_2d)} "
                f"coverage={response_mask_2d.float().mean().item():.4f}"
            )
            if G_eff > 1:
                show_n = min(batch_size, 2)
                for i in range(show_n):
                    idx0 = i * G_eff
                    idx1 = idx0 + G_eff
                    c0 = tokens_audio[idx0:idx1, :, 0]
                    mask = response_mask_2d[idx0:idx1, :] & (c0 != args.pad_token)
                    pair_ratios = []
                    for g1 in range(G_eff):
                        for g2 in range(g1 + 1, G_eff):
                            valid = mask[g1] & mask[g2]
                            denom = valid.sum()
                            if denom.item() > 0:
                                diff = (c0[g1] != c0[g2]) & valid
                                pair_ratios.append(diff.float().sum() / denom.float())
                    if pair_ratios:
                        pr = torch.stack(pair_ratios)
                        mean_pair = pr.mean().item()
                        min_pair = pr.min().item()
                        max_pair = pr.max().item()
                    else:
                        mean_pair = min_pair = max_pair = 0.0
                    mean_valid = mask.float().sum(dim=1).mean().item()
                    logging.info(
                        f"  G-diversity[{i}] c0 pair_diff mean={mean_pair:.4f} "
                        f"min={min_pair:.4f} max={max_pair:.4f} valid_tok_mean={mean_valid:.1f}"
                    )

        # ---- rewards & advantages (per-group; detok once) ----
        group_adv_flat = []
        group_reward_mean_global = []
        group_reward_std_global = []

        if not group_samples:
            raise RuntimeError("No group samples collected; check layer_groups and sampling.")

        group_gen = []
        for s in group_samples:
            gen = s["generated_seqs"].view(batch_size, G_eff, T_full, D)
            group_gen.append(gen)
        all_gen = torch.cat(group_gen, dim=1)
        all_gen_flat = all_gen.reshape(batch_size * G_eff * len(layer_groups), T_full, D)

        rewards_full = compute_rewards(
            generated_seqs=all_gen_flat,
            prompt_lengths=winner_prompt_lengths,
            args=args,
            codec=codec,
            reward_fn=logmel_reward,
            gt_tokens_btc=full_tokens,
            example_ids=example_ids,
            debug=do_debug,
            group_indices=None,
        )

        r_logmel_mean_local = getattr(args, "_last_r_logmel", rewards_full).mean().detach()
        r_mert_mean_local = getattr(args, "_last_r_mert", torch.zeros_like(rewards_full)).mean().detach()
        reward_term_cos_local = torch.tensor(float("nan"), device=device, dtype=torch.float32)
        reward_term_neg_ratio_local = torch.tensor(float("nan"), device=device, dtype=torch.float32)
        reward_attr_logmel_local = torch.tensor(float("nan"), device=device, dtype=torch.float32)
        reward_attr_mert_local = torch.tensor(float("nan"), device=device, dtype=torch.float32)
        r_logmel_vec = getattr(args, "_last_r_logmel", None)
        r_mert_vec = getattr(args, "_last_r_mert", None)
        if torch.is_tensor(r_logmel_vec) and torch.is_tensor(r_mert_vec):
            rl = r_logmel_vec.detach().to(device=device, dtype=torch.float32).reshape(-1)
            rm = r_mert_vec.detach().to(device=device, dtype=torch.float32).reshape(-1)
            if rl.numel() == rm.numel() and rl.numel() > 1:
                al = rl - rl.mean()
                am = rm - rm.mean()
                denom = torch.linalg.norm(al) * torch.linalg.norm(am) + 1e-12
                reward_term_cos_local = torch.dot(al, am) / denom
                reward_term_neg_ratio_local = (al * am < 0).float().mean()
                mag_logmel = abs(float(getattr(args, "w_logmel", 0.0))) * al.abs().mean()
                mag_mert = abs(float(getattr(args, "w_mert", 1.0))) * am.abs().mean()
                mag_denom = mag_logmel + mag_mert + 1e-12
                reward_attr_logmel_local = mag_logmel / mag_denom
                reward_attr_mert_local = mag_mert / mag_denom

        rewards_bg = rewards_full.view(batch_size, G_eff * len(layer_groups)).to(torch.float32)

        for g_idx in range(len(layer_groups)):
            rewards_local = rewards_bg[:, g_idx * G_eff:(g_idx + 1) * G_eff]
            rewards_pad = torch.zeros((batch_size, G_local), device=device, dtype=torch.float32)
            rewards_pad[:, :G_eff] = rewards_local

            if dist.is_initialized():
                gathered = [torch.empty_like(rewards_pad) for _ in range(W)]
                dist.all_gather(gathered, rewards_pad)
                rewards_all = torch.stack(gathered, dim=0)
                rewards_all = rewards_all.permute(1, 0, 2).reshape(batch_size, W * G_local)
            else:
                rewards_all = rewards_pad

            rewards_all = rewards_all[:, :G_global]
            reward_mean_global = rewards_all.mean()
            reward_std_global = rewards_all.std(unbiased=False)

            if do_debug and g_idx == 0:
                logging.info(
                    f"  Rewards[g0] local mean={rewards_local.mean().item():.4f} "
                    f"std={rewards_local.std(unbiased=False).item():.4f}"
                )

            mean_rewards = rewards_all.mean(dim=1, keepdim=True)
            std_rewards = rewards_all.std(dim=1, keepdim=True, unbiased=False)
            advantages_all = (rewards_all - mean_rewards) / (std_rewards + 1e-4)
            adv_clip_max = float(getattr(args, "grpo_adv_clip_max", 5.0))
            advantages_all = torch.clamp(advantages_all, -adv_clip_max, adv_clip_max)

            advantages_local = advantages_all[:, g_start:g_end]
            adv_flat = advantages_local.reshape(-1)

            group_adv_flat.append(adv_flat)
            group_reward_mean_global.append(reward_mean_global.detach().clone())
            group_reward_std_global.append(reward_std_global.detach().clone())
            group_samples[g_idx]["adv_flat"] = adv_flat

        # ---- group-level ratio loss + per-group backward ----
        group_ratio = []
        group_logp_new_mean = []
        group_logp_ref_mean = []
        group_kl_mean = []
        group_loss_mean = []
        group_clip_frac = []
        group_ntp_loss_mean = []
        group_betas = None
        beta_spec = getattr(args, "grpo_beta_groups", None)
        if beta_spec is not None:
            if isinstance(beta_spec, str):
                parts = [p.strip() for p in beta_spec.replace(";", ",").split(",") if p.strip()]
                group_betas = [float(p) for p in parts]
            elif isinstance(beta_spec, (list, tuple)):
                group_betas = [float(x) for x in beta_spec]
            else:
                group_betas = [float(beta_spec)]
            if len(group_betas) == 1 and len(layer_groups) > 1:
                group_betas = group_betas * len(layer_groups)
            if len(group_betas) != len(layer_groups):
                raise ValueError(
                    f"grpo_beta_groups length {len(group_betas)} != num_groups {len(layer_groups)}"
                )
        else:
            group_betas = [float(args.grpo_beta)] * len(layer_groups)

        if do_debug:
            logging.info(f"[STAGE][LAYERED] layer_groups={layer_groups}")
            logging.info(f"[STAGE][LAYERED] group_betas={group_betas}")

        weighted_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        clip_num_sum = torch.zeros((), device=device, dtype=torch.float32)
        clip_den_sum = torch.zeros((), device=device, dtype=torch.float32)
        probe_this_step = bool(strict_probe is not None and strict_probe.should_probe(global_step_among_all))
        probe_group_losses: List[torch.Tensor] = []
        probe_group_labels: List[str] = []
        probe_metrics_local: Dict[str, float] = {}

        with sub_reporter.measure_time("backward_time"):
            if was_training:
                model.train()

            for g_idx, group in enumerate(layer_groups):
                sample = group_samples[g_idx]
                tokens_audio = sample["tokens_audio"]
                old_logprob_tok = sample["old_logprob_tok"]
                response_mask_2d = sample["response_mask"]
                generated_seqs = sample["generated_seqs"]
                noisy_full = sample["noisy_full"]
                noisy_mask = sample["noisy_mask"]
                noise_mask_labels = sample.get("noise_mask_labels", None)  # [B, T-1, K] or None

                adv_flat = group_adv_flat[g_idx].detach()

                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    tf_out_g = tf_runner.forward_parallel_tf(
                        full_tokens=noisy_full,
                        full_masks=noisy_mask,
                        continuous_segments=continuous_segments,
                        starts=winner_starts,
                        noise_ratio=0.0,
                        noise_group_indices=None,
                        debug=False,
                    )
                with torch.no_grad():
                    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                        ref_out_g = ref_tf_runner.forward_parallel_tf(
                            full_tokens=noisy_full,
                            full_masks=noisy_mask,
                            continuous_segments=continuous_segments,
                            starts=winner_starts,
                            noise_ratio=0.0,
                            noise_group_indices=None,
                            debug=False,
                        )

                c0_logits = tf_out_g["c0_logits"]
                ci_logits = tf_out_g["ci_logits"]
                ref_c0_logits = ref_out_g["c0_logits"]
                ref_ci_logits = ref_out_g["ci_logits"]

                group_ci_abs = [k for k in group if k > 0]
                if len(group_ci_abs) > 1 and ci_logits is not None and ci_logits.numel() > 0:
                    noisy_full_rep = noisy_full.repeat_interleave(G_eff, dim=0)
                    noisy_mask_rep = noisy_mask.repeat_interleave(G_eff, dim=0)
                    cs_rep = continuous_segments.repeat_interleave(G_eff, dim=0)
                    starts_rep = winner_starts.repeat_interleave(G_eff, dim=0)
                    sampled_local_labels = noisy_full_rep[:, 1:, :K].clone()
                    ar_cb_mask = torch.zeros((1, 1, K), device=device, dtype=torch.bool)
                    ar_cb_mask[:, :, group] = True
                    ar_replace_mask = response_mask_2d.unsqueeze(-1) & ar_cb_mask
                    sampled_local_labels = torch.where(ar_replace_mask, tokens_audio, sampled_local_labels)
                    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                        pol_ar_out = tf_runner.forward_parallel_tf(
                            full_tokens=noisy_full_rep,
                            full_masks=noisy_mask_rep,
                            continuous_segments=cs_rep,
                            starts=starts_rep,
                            noise_ratio=0.0,
                            labels_override=sampled_local_labels,
                            debug=False,
                        )
                    with torch.no_grad():
                        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                            ref_ar_out = ref_tf_runner.forward_parallel_tf(
                                full_tokens=noisy_full_rep,
                                full_masks=noisy_mask_rep,
                                continuous_segments=cs_rep,
                                starts=starts_rep,
                                noise_ratio=0.0,
                                labels_override=sampled_local_labels,
                                debug=False,
                            )
                    c0_logits_rep = pol_ar_out["c0_logits"]
                    ci_logits_rep = pol_ar_out["ci_logits"]
                    ref_c0_logits_rep = ref_ar_out["c0_logits"]
                    ref_ci_logits_rep = ref_ar_out["ci_logits"]
                else:
                    c0_logits_rep = c0_logits.repeat_interleave(G_eff, dim=0)
                    ref_c0_logits_rep = ref_c0_logits.repeat_interleave(G_eff, dim=0)
                    if ci_logits is not None and ci_logits.numel() > 0:
                        ci_logits_rep = ci_logits.repeat_interleave(G_eff, dim=0)
                    else:
                        ci_logits_rep = None
                    if ref_ci_logits is not None and ref_ci_logits.numel() > 0:
                        ref_ci_logits_rep = ref_ci_logits.repeat_interleave(G_eff, dim=0)
                    else:
                        ref_ci_logits_rep = None

                logp_new_g, logp_ref_g, kl_seq_g = group_logprob_and_kl(
                    c0_logits=c0_logits_rep,
                    ci_logits=ci_logits_rep,
                    ref_c0_logits=ref_c0_logits_rep,
                    ref_ci_logits=ref_ci_logits_rep,
                    labels_audio=tokens_audio,
                    response_mask_2d=response_mask_2d,
                    pad_token=args.pad_token,
                    group_indices=group,
                    tf_runner=tf_runner,
                    temperature=float(getattr(args, "temperature", 1.0)),
                    top_k=int(getattr(args, "top_k", 0)),
                    top_p=float(getattr(args, "top_p", 1.0)),
                )

                logp_new_tok_g = group_logprob_per_token_from_logits(
                    c0_logits=c0_logits_rep,
                    ci_logits=ci_logits_rep,
                    labels_audio=tokens_audio,
                    pad_token=args.pad_token,
                    group_indices=group,
                    tf_runner=tf_runner,
                    temperature=float(getattr(args, "temperature", 1.0)),
                    top_k=int(getattr(args, "top_k", 0)),
                    top_p=float(getattr(args, "top_p", 1.0)),
                )
                logp_old_tok_g = old_logprob_tok.to(logp_new_tok_g.dtype)
                ratio_tok = torch.exp(logp_new_tok_g - logp_old_tok_g)
                clip_range = float(getattr(args, "grpo_clip_range", 0.15))
                ratio_clipped = torch.clamp(ratio_tok, 1.0 - clip_range, 1.0 + clip_range)

                group_mask = response_mask_2d.unsqueeze(-1) & (generated_seqs[:, 1:, :K] != args.pad_token)
                if group:
                    sel = torch.tensor(group, device=device, dtype=torch.long)
                    group_sel = torch.zeros((1, 1, K), device=device, dtype=torch.bool)
                    group_sel.index_fill_(2, sel, True)
                    group_mask = group_mask & group_sel
                else:
                    group_mask = torch.zeros_like(group_mask)

                adv_tok = adv_flat.view(-1, 1, 1)
                per_token_unclipped = -adv_tok * ratio_tok
                per_token_clipped = -adv_tok * ratio_clipped
                per_token_loss = torch.maximum(per_token_unclipped, per_token_clipped)

                denom = group_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
                seq_loss = (per_token_loss * group_mask.float()).sum(dim=(1, 2)) / denom
                ratio_g = ((ratio_tok * group_mask.float()).sum(dim=(1, 2)) / denom).detach()
                clip_num = ((ratio_tok != ratio_clipped) & group_mask).float().sum()
                clip_den = group_mask.float().sum().clamp_min(1.0)
                clip_frac_g = (clip_num / clip_den).detach()

                group_ratio.append(ratio_g)
                group_logp_new_mean.append(logp_new_g.mean().detach())
                group_logp_ref_mean.append(logp_ref_g.mean().detach())
                kl_mean_g = kl_seq_g.mean()
                group_kl_mean.append(kl_mean_g.detach())

                per_group_loss = seq_loss.mean()
                group_loss_mean.append(per_group_loss.detach())
                group_clip_frac.append(clip_frac_g)

                # ---- L_reg: full-sequence NLL on clean targets under perturbed context (Eq. 6) ----
                ntp_loss_g = torch.zeros((), device=device, dtype=torch.float32)
                w_ntp = float(getattr(args, "ntp_noise_weight", 0.0))
                if w_ntp > 0.0:
                    labels_audio_gt = tf_out_g["labels_audio"]  # [B, T-1, K] clean GT labels
                    resp_mask_b = resp_mask_bt_base  # [B, T-1]
                    n_cb_count = 0
                    # c0: slot 0
                    if 0 in group:
                        lgt_c0 = c0_logits.float()  # [B, T-1, V]
                        tgt_c0 = labels_audio_gt[:, :, 0]  # [B, T-1]
                        valid_c0 = resp_mask_b & (tgt_c0 != args.pad_token)
                        if valid_c0.any():
                            ce_c0 = F.cross_entropy(
                                lgt_c0.reshape(-1, lgt_c0.size(-1)),
                                tgt_c0.reshape(-1),
                                reduction="none",
                            ).reshape_as(tgt_c0)
                            ntp_loss_g = ntp_loss_g + (ce_c0 * valid_c0.float()).sum() / valid_c0.float().sum().clamp_min(1.0)
                            n_cb_count += 1
                    # ci: slots 1..K-1
                    if ci_logits is not None and ci_logits.numel() > 0:
                        n_cb = int(ci_logits.shape[2])
                        for cb_abs in group:
                            if cb_abs == 0:
                                continue
                            ci_k = cb_abs - 1
                            if ci_k >= n_cb:
                                continue
                            lgt_ci = ci_logits[:, :, ci_k, :].float()  # [B, T-1, V]
                            tgt_ci = labels_audio_gt[:, :, cb_abs]     # [B, T-1]
                            valid_ci = resp_mask_b & (tgt_ci != args.pad_token)
                            if not valid_ci.any():
                                continue
                            ce_ci = F.cross_entropy(
                                lgt_ci.reshape(-1, lgt_ci.size(-1)),
                                tgt_ci.reshape(-1),
                                reduction="none",
                            ).reshape_as(tgt_ci)
                            ntp_loss_g = ntp_loss_g + (ce_ci * valid_ci.float()).sum() / valid_ci.float().sum().clamp_min(1.0)
                            n_cb_count += 1
                    if n_cb_count > 1:
                        ntp_loss_g = ntp_loss_g / float(n_cb_count)

                beta_g = float(group_betas[g_idx])
                group_ntp_loss_mean.append(ntp_loss_g.detach().clone())
                loss_g = per_group_loss + beta_g * kl_mean_g + w_ntp * ntp_loss_g
                loss_g = loss_g * (float(G_eff) / float(G_global))
                loss_g = loss_g / args.grad_accum
                if probe_this_step:
                    probe_group_losses.append(loss_g)
                    probe_group_labels.append(f"g{g_idx}")
                    # Per-codebook probe: one scalar loss per codebook in this group.
                    scale = (float(G_eff) / float(G_global)) / args.grad_accum
                    for cb_idx in group:
                        cb_mask = response_mask_2d.unsqueeze(-1) & (generated_seqs[:, 1:, cb_idx:cb_idx+1] != args.pad_token)
                        cb_seq_loss = (per_token_loss[:, :, cb_idx:cb_idx+1] * cb_mask.float()).sum(dim=(1, 2))
                        cb_loss = cb_seq_loss.mean() * scale
                        probe_group_losses.append(cb_loss)
                        probe_group_labels.append(f"g{g_idx}_cb{cb_idx}")
                else:
                    loss_g.backward()

                weighted_kl_sum = weighted_kl_sum + beta_g * kl_mean_g.detach()
                clip_num_sum = clip_num_sum + clip_num
                clip_den_sum = clip_den_sum + clip_den

                del tf_out_g, ref_out_g, noisy_full, noisy_mask
                del logp_new_g, logp_ref_g, kl_seq_g, ratio_g
                del logp_new_tok_g, logp_old_tok_g, ratio_tok, ratio_clipped
                del per_token_unclipped, per_token_clipped, per_token_loss, seq_loss, adv_tok
                if not probe_this_step:
                    del loss_g
                del per_group_loss, adv_flat, ntp_loss_g

            if probe_this_step and probe_group_losses:
                probe_metrics_local = strict_probe.run(
                    step=int(global_step_among_all),
                    group_losses=probe_group_losses,
                    group_labels=probe_group_labels,
                )
                # run() zeroed grads internally; do the real backward now.
                total_probe_loss = torch.stack(probe_group_losses, dim=0).sum()
                total_probe_loss.backward()
                del total_probe_loss
                del probe_group_losses

            if was_training:
                model.train()

        if do_debug:
            for g_idx, (lp_new, lp_ref) in enumerate(zip(group_logp_new_mean, group_logp_ref_mean)):
                logging.info(
                    f"[STAGE][LAYERED] group{g_idx} logp_new mean={lp_new.item():.4f} "
                    f"logp_ref mean={lp_ref.item():.4f}"
                )
            if group_kl_mean:
                logging.info(f"[STAGE][LAYERED] kl_mean={torch.stack(group_kl_mean).sum().item():.4f}")

        ratio_all = torch.cat(group_ratio, dim=0)
        adv_all = torch.cat(group_adv_flat, dim=0)

        adv_mean_tensor = adv_all.mean().detach()
        adv_std_tensor = adv_all.std(unbiased=False).detach()
        ratio_mean_tensor = ratio_all.mean().detach()
        ratio_std_tensor = ratio_all.std(unbiased=False).detach()
        clip_frac_tensor = (clip_num_sum / clip_den_sum.clamp_min(1.0)).detach()
        swan_scalar_local = {
            "adv_mean": adv_mean_tensor,
            "adv_std": adv_std_tensor,
            "ratio_mean": ratio_mean_tensor,
            "ratio_std": ratio_std_tensor,
            "clip_frac": clip_frac_tensor,
            "reward_term_cos": reward_term_cos_local.detach(),
            "reward_term_neg_ratio": reward_term_neg_ratio_local.detach(),
            "reward_attr_logmel": reward_attr_logmel_local.detach(),
            "reward_attr_mert": reward_attr_mert_local.detach(),
        }
        probe_scalar_local = {}
        for k, v in probe_metrics_local.items():
            probe_scalar_local[k] = torch.tensor(float(v), device=device, dtype=torch.float32)
        swan_group_metrics = {}
        for g_idx in range(len(layer_groups)):
            swan_group_metrics[f"train/adv_g{g_idx}"] = group_adv_flat[g_idx].mean().detach()
            swan_group_metrics[f"train/ratio_g{g_idx}"] = group_ratio[g_idx].mean().detach()
            swan_group_metrics[f"train/logp_new_g{g_idx}"] = group_logp_new_mean[g_idx]
            swan_group_metrics[f"train/logp_ref_g{g_idx}"] = group_logp_ref_mean[g_idx]
            swan_group_metrics[f"train/kl_g{g_idx}"] = group_kl_mean[g_idx]
            swan_group_metrics[f"train/clip_frac_g{g_idx}"] = group_clip_frac[g_idx]
            swan_group_metrics[f"train/reward_g{g_idx}"] = group_reward_mean_global[g_idx].detach()
            swan_group_metrics[f"train/reward_std_g{g_idx}"] = group_reward_std_global[g_idx].detach()
            swan_group_metrics[f"train/ntp_loss_g{g_idx}"] = group_ntp_loss_mean[g_idx]

        if do_debug:
            logging.info(
                f"  Adv mean={adv_mean_tensor.item():.4f} std={adv_std_tensor.item():.4f} "
                f"clip_max={float(getattr(args, 'grpo_adv_clip_max', 5.0))}"
            )
            logging.info(
                f"  Ratio mean={ratio_mean_tensor.item():.4f} std={ratio_std_tensor.item():.4f}"
            )

        loss_group = torch.stack(group_loss_mean, dim=0).sum() if group_loss_mean else torch.zeros((), device=device)
        mean_kl = torch.stack(group_kl_mean, dim=0).sum() if group_kl_mean else torch.zeros((), device=device)
        loss_local_mean = loss_group + weighted_kl_sum
        mean_adv = adv_mean_tensor

        if do_debug:
            lr = optimizer.param_groups[0].get("lr", None)
            logging.info(
                "[STAGE][LOSS] "
                f"loss={loss_local_mean.item():.6f} mean_kl={mean_kl.item():.6f} lr={lr}"
            )

        # choose last group's reward stats for logging
        reward_mean_global = group_reward_mean_global[-1]
        reward_std_global = group_reward_std_global[-1]

        metrics = {
            'loss': loss_local_mean.detach(),
            'reward_mean': reward_mean_global.detach(),
            'reward_std': reward_std_global.detach(),
            'kl_mean': mean_kl.clone().detach(),
            'reward_logmel_mean': r_logmel_mean_local,
            'reward_mert_mean': r_mert_mean_local,
        }

        if dist.is_initialized():
            with torch.no_grad():
                for v in swan_scalar_local.values():
                    dist.all_reduce(v, dist.ReduceOp.AVG)
                for v in probe_scalar_local.values():
                    dist.all_reduce(v, dist.ReduceOp.AVG)
                for v in swan_group_metrics.values():
                    dist.all_reduce(v, dist.ReduceOp.AVG)

        # all_reduce metrics (including component means) once
        if dist.is_initialized():
            for k, v in metrics.items():
                dist.all_reduce(v, dist.ReduceOp.AVG)

        sub_reporter.register(metrics, weight=batch_size * G_global)

        with sub_reporter.measure_time("optim_time"):
            if b_idx % args.grad_accum == 0:
                grad_norm = model.clip_grad_norm_(args.grad_clip)

                if do_debug and grad_norm is not None:
                    logging.info(f"  Grad Norm: {grad_norm.item():.4f}")

                local_nan = bool(grad_norm is None)
                if (not local_nan) and torch.is_tensor(grad_norm):
                    local_nan = bool(torch.isnan(grad_norm).item())

                nan_flag = torch.tensor(1 if local_nan else 0, device=device, dtype=torch.int32)
                if dist.is_initialized():
                    dist.all_reduce(nan_flag, op=dist.ReduceOp.MAX)
                has_any_nan = bool(nan_flag.item() > 0)

                if has_any_nan:
                    if _is_rank0():
                        logging.warning(
                            f"Step {global_step}: detected NaN grad norm on at least one rank, "
                            "skipping optimizer update on all ranks"
                        )
                    optimizer.zero_grad()
                else:
                    optimizer.step()
                    if scheduler:
                        scheduler.step()
                    optimizer_step += 1

                    gradmon_should_log = (
                        grad_monitor is not None and grad_monitor.should_log(optimizer_step)
                    )
                    if grad_monitor is not None:
                        if getattr(grad_monitor, "debug", False):
                            logging.info(
                                f"[GRADMON][DBG] maybe_log call: epoch={epoch} batch={b_idx} "
                                f"optimizer_step={optimizer_step} global_step_among_all={global_step_among_all}"
                            )
                        grad_monitor.maybe_log(optimizer_step)
                    if (
                        gradmon_should_log
                        and dist.is_initialized()
                        and grad_monitor is not None
                        and grad_monitor.requires_barrier()
                    ):
                        # Keep all ranks aligned when rank0 does heavier grad monitor work.
                        dist.barrier()
                    optimizer.zero_grad()

                if do_debug:
                    logging.info(f"[STAGE][OPT] {_cuda_mem_info()}")

                # keep TB, and ALSO log scalars to SwanLab (rank0)
                if args.rank == 0:
                    if writer:
                        writer.add_scalar('train/loss', metrics['loss'].item(), global_step_among_all)
                        writer.add_scalar('train/reward', metrics['reward_mean'].item(), global_step_among_all)
                        writer.add_scalar('train/reward_std', metrics['reward_std'].item(), global_step_among_all)
                        writer.add_scalar('train/kl', metrics['kl_mean'].item(), global_step_among_all)
                        writer.add_scalar('train/reward_term_cos', swan_scalar_local["reward_term_cos"].item(), global_step_among_all)
                        writer.add_scalar('train/reward_term_neg_ratio', swan_scalar_local["reward_term_neg_ratio"].item(), global_step_among_all)
                        writer.add_scalar('train/reward_attr_logmel', swan_scalar_local["reward_attr_logmel"].item(), global_step_among_all)
                        writer.add_scalar('train/reward_attr_mert', swan_scalar_local["reward_attr_mert"].item(), global_step_among_all)
                        for k, v in probe_scalar_local.items():
                            writer.add_scalar(f"probe/{k}", float(v.item()), global_step_among_all)

                        # ✅ NEW: reward components
                        writer.add_scalar('train/reward_logmel', metrics['reward_logmel_mean'].item(), global_step_among_all)
                        writer.add_scalar('train/reward_mert', metrics['reward_mert_mean'].item(), global_step_among_all)

                    if _SWANLAB_AVAILABLE:
                        swanlab.log(
                            {
                                "train/loss": float(metrics["loss"].item()),
                                "train/reward": float(metrics["reward_mean"].item()),
                                "train/reward_std": float(metrics["reward_std"].item()),
                                "train/kl": float(metrics["kl_mean"].item()),
                                "train/adv_mean": float(swan_scalar_local["adv_mean"].item()),
                                "train/adv_std": float(swan_scalar_local["adv_std"].item()),
                                "train/ratio_mean": float(swan_scalar_local["ratio_mean"].item()),
                                "train/ratio_std": float(swan_scalar_local["ratio_std"].item()),
                                "train/clip_frac": float(swan_scalar_local["clip_frac"].item()),
                                "train/reward_term_cos": float(swan_scalar_local["reward_term_cos"].item()),
                                "train/reward_term_neg_ratio": float(swan_scalar_local["reward_term_neg_ratio"].item()),
                                "train/reward_attr_logmel": float(swan_scalar_local["reward_attr_logmel"].item()),
                                "train/reward_attr_mert": float(swan_scalar_local["reward_attr_mert"].item()),
                                "train/reward_logmel": float(metrics["reward_logmel_mean"].item()),
                                "train/reward_mert": float(metrics["reward_mert_mean"].item()),
                                **{f"probe/{k}": float(v.item()) for k, v in probe_scalar_local.items()},
                                **{k: float(v.item()) for k, v in swan_group_metrics.items()},
                            },
                            step=int(global_step_among_all),
                        )

        del group_samples
        sub_reporter.next()

        if b_idx % args.print_freq == 0:
            logging.info(sub_reporter.log_message(-args.print_freq))

        if args.save_interval > 0 and global_step % args.save_interval == 0:
            save_checkpoint(args.exp_dir + f"/ep{epoch}-iter{b_idx}.checkpoint", model, optimizer, scheduler, parent_reporter)
if __name__ == '__main__':
    main()
