"""Register ming_tiny.fla_torch as the `fla` package, for remote-code models that import fla-core directly
(Ming-3.0-asr-tiny, Ming-3.0-audio-tiny/-flash) on machines without Triton (Apple MPS, CPU, Windows).

    from ming_tiny import fla_shim; fla_shim.install()     # before AutoModel.from_pretrained(..., trust_remote_code=True)

Does nothing if a real `fla` is already importable, unless force=True.
"""
import importlib.util
import sys
import types

import torch
import torch.nn.functional as F

from . import fla_torch as ft


def prepare_lens_from_mask(mask):
    return mask.sum(dim=-1, dtype=torch.int32)


def prepare_cu_seqlens_from_mask(mask, out_dtype=torch.int32):
    return F.pad(prepare_lens_from_mask(mask).cumsum(dim=0, dtype=out_dtype), (1, 0))


def install(force: bool = False) -> bool:
    if not force and ("fla" in sys.modules or importlib.util.find_spec("fla") is not None):
        return False

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        m.__path__ = []
        sys.modules[name] = m
        return m

    mod("fla", __version__="0.0-ming-torch-shim")
    mod("fla.modules", FusedRMSNormGated=ft.FusedRMSNormGated, ShortConvolution=ft.ShortConvolution)
    mod("fla.ops")
    mod("fla.ops.kda", chunk_kda=ft.chunk_kda, fused_recurrent_kda=ft.fused_recurrent_kda)
    mod("fla.ops.simple_gla", chunk_simple_gla=ft.chunk_simple_gla,
        fused_recurrent_simple_gla=ft.fused_recurrent_simple_gla)
    mod("fla.ops.simple_gla.chunk", chunk_simple_gla=ft.chunk_simple_gla)
    mod("fla.ops.simple_gla.fused_recurrent", fused_recurrent_simple_gla=ft.fused_recurrent_simple_gla)
    mod("fla.ops.utils")
    mod("fla.ops.utils.index", prepare_cu_seqlens_from_mask=prepare_cu_seqlens_from_mask,
        prepare_lens_from_mask=prepare_lens_from_mask)
    mod("fla.utils", tensor_cache=ft.tensor_cache)
    return True
