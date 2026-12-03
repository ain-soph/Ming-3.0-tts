"""Load Ming-3.0-tts-tiny with exact released values in less memory: bf16 *storage*, fp32 *compute*.

The release stores most tensors in bf16 (1416 of 1475 source tensors). An fp32 copy of a bf16 tensor is an exact
upcast, so a frozen nn.Linear can keep its bf16 weight and upcast it inside forward():
``F.linear(x, w_bf16.float())`` receives the identical fp32 operand an fp32-loaded model would, so outputs are
bitwise identical while the weight takes half the memory. Everything else (norms, embeddings, gates, routers,
expert_bias, KDA A_log/dt_bias, audio VAE, DiT heads) is held in fp32, and the release's fp32 tensors are loaded
from the checkpoint in fp32 (never via a bf16 round trip).

Use only for frozen weights: trained parameters (LoRA adapters, fully fine-tuned tensors) must be fp32 masters.

    from ming_tiny.storage import bf16_storage_loading
    with bf16_storage_loading():
        engine = MingTinyEngine(model_dir, device="mps", dtype="fp32")   # or MingTinyTTS.from_pretrained(..., dtype="fp32")
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def checkpoint_dtypes(model_dir: str) -> dict:
    """{tensor name: 'BF16'|'F32'|...} from the safetensors headers (no tensor data read)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name != "__metadata__":
                out[name] = meta["dtype"]
    return out


class _UpcastLinearFn(torch.autograd.Function):
    """y = x @ w.float().T + b with a FROZEN bf16 weight; saves the bf16 tensor (not an fp32 copy) for backward.
    Forward and dx are the same ops as F.linear on the fp32 upcast, hence bitwise equal."""

    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(w)
        return F.linear(x, w.to(x.dtype), b)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        gx = g @ w.to(g.dtype) if ctx.needs_input_grad[0] else None
        return gx, None, None


def _upcast_linear_forward(self, x):
    # fp32 compute: a stray half-precision activation is promoted too (an fp32 model would never produce one).
    if x.dtype in (torch.bfloat16, torch.float16):
        x = x.float()
    b = None if self.bias is None else self.bias.to(x.dtype)
    if torch.is_grad_enabled() and x.requires_grad and not self.weight.requires_grad and \
            (b is None or not b.requires_grad):
        return _UpcastLinearFn.apply(x, self.weight, b)
    return F.linear(x, self.weight.to(x.dtype), b)


def mark_bf16_linear(module: nn.Linear) -> None:
    module.forward = types.MethodType(_upcast_linear_forward, module)
    module._ming_bf16_storage = True


def apply_bf16_storage(model: nn.Module, model_dir: str, *, verify: bool = True, exclude_prefixes=()) -> dict:
    """Convert an fp32-or-bf16-loaded model in place: Linear weights that are BF16 in the checkpoint -> bf16 storage
    with upcast forward; every other parameter/buffer -> fp32 (released F32 tensors re-read exactly from disk)."""
    from safetensors import safe_open

    dtypes = checkpoint_dtypes(model_dir)
    stats = {"linear_bf16": 0, "linear_bf16_params": 0, "fp32_from_ckpt": 0, "other_fp32": 0}
    linear_weights = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and dtypes.get(f"{name}.weight") == "BF16" and \
                not any(name == p or name.startswith(p + ".") for p in exclude_prefixes):
            w = mod.weight.data
            wb = w.to(torch.bfloat16)
            if verify and w.dtype != torch.bfloat16 and not torch.equal(wb.float(), w.float()):
                raise ValueError(f"{name}.weight is not exactly bf16-representable")
            mod.weight = nn.Parameter(wb, requires_grad=False)
            mark_bf16_linear(mod)
            linear_weights.add(f"{name}.weight")
            stats["linear_bf16"] += 1
            stats["linear_bf16_params"] += wb.numel()
    # Released fp32 tensors: read them from disk in fp32.
    f32_names = {k for k, v in dtypes.items() if v == "F32"}
    by_file = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(path, framework="pt") as h:
            keys = set(h.keys()) & f32_names
            if keys:
                by_file[path] = keys
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    for path, keys in by_file.items():
        with safe_open(path, framework="pt") as h:
            for k in keys:
                t = params.get(k) if k in params else buffers.get(k)
                if t is None:
                    continue
                t.data = h.get_tensor(k).to(torch.float32).to(t.device)
                stats["fp32_from_ckpt"] += 1
    for name, p in model.named_parameters():
        if name not in linear_weights and p.dtype != torch.float32 and p.is_floating_point():
            p.data = p.data.float()
            stats["other_fp32"] += 1
    for name, b in model.named_buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            b.data = b.data.float()
    return stats


def restore_fp32_buffers(model: nn.Module, model_dir: str) -> list:
    """Safeguard: floating buffers that are NOT in the checkpoint are computed in __init__; if a model computed one
    under the torch_dtype=bf16 default dtype, a later .float() would keep the bf16 rounding. Rebuild them in fp32
    exactly as an fp32 from_pretrained would: a parameter-less fp32 skeleton of the same class/config (params on
    meta, buffers real, no weight init; ~2 s), then copy those buffers over. Returns the names replaced.
    For Ming-3.0-tts-tiny all 56 such buffers (rotary inv_freq, ...) are already fp32 and bit-identical, so this
    changes no values there (the iSTFT window is a checkpoint tensor and is loaded from it)."""
    import copy
    from accelerate import init_empty_weights
    from transformers.modeling_utils import no_init_weights

    in_ckpt = set(checkpoint_dtypes(model_dir))
    want = [n for n, b in model.named_buffers() if b.is_floating_point() and n not in in_ckpt]
    if not want:
        return []
    cls = type(model)
    cfg = copy.deepcopy(model.config)
    dtype_orig = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with no_init_weights(), init_empty_weights():
            ref = cls(cfg)
    finally:
        torch.set_default_dtype(dtype_orig)
    ref_bufs = dict(ref.named_buffers())
    mods = dict(model.named_modules())
    done = []
    for n in want:
        r = ref_bufs.get(n)
        if r is None or r.device.type == "meta":
            continue
        mod_name, _, leaf = n.rpartition(".")
        mod = mods[mod_name]
        old = mod._buffers[leaf]
        mod._buffers[leaf] = r.detach().to(device=old.device, dtype=torch.float32).clone()
        done.append(n)
    return done


@contextlib.contextmanager
def bf16_storage_loading(exclude_prefixes=()):
    """While active, LingV3TTSForConditionalGeneration.from_pretrained loads in bf16 storage / fp32 compute."""
    from .modeling_lingv3_tts import LingV3TTSForConditionalGeneration as M

    orig = M.from_pretrained.__func__

    def patched(cls, model_dir, *args, **kwargs):
        kwargs["torch_dtype"] = torch.bfloat16
        model = orig(cls, model_dir, *args, **kwargs)
        model._ming_storage_stats = apply_bf16_storage(model, str(model_dir), exclude_prefixes=exclude_prefixes)
        model._ming_storage_stats["fp32_rebuilt_buffers"] = restore_fp32_buffers(model, str(model_dir))
        return model

    M.from_pretrained = classmethod(patched)
    try:
        yield
    finally:
        M.from_pretrained = classmethod(orig)
