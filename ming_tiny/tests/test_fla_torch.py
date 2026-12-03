"""Tests for ming_tiny.fla_torch (pure-torch fla fallback).

Run: python -m pytest -q tests/test_fla_torch.py
Optional: FLA_SRC=/path/to/flash-linear-attention checkout (tag v0.4.2) also compares against fla's own naive
reference functions (loaded by file path, so Triton is not needed).
"""
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ming_tiny import fla_torch as ft

torch.manual_seed(0)


def ref_recurrent_kda(q, k, v, g, beta, scale, S0=None):
    """fp64 token-by-token delta rule (same algebra as fla naive_recurrent_kda)."""
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    B, T, H, K = q.shape
    S = torch.zeros(B, H, K, v.shape[-1], dtype=torch.float64) if S0 is None else S0.double().clone()
    o = torch.zeros_like(v)
    q = q * scale
    for t in range(T):
        S = S * g[:, t].exp()[..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * k[:, t], v[:, t] - (k[:, t, ..., None] * S).sum(-2))
        o[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t], S)
    return o, S


def make_inputs(B=2, T=77, H=3, K=16, V=12, dtype=torch.float32, lower_bound=-5.0):
    q = torch.randn(B, T, H, K, dtype=dtype)
    k = torch.randn(B, T, H, K, dtype=dtype)
    v = torch.randn(B, T, H, V, dtype=dtype)
    graw = torch.randn(B, T, H, K, dtype=dtype) * 2
    beta = torch.rand(B, T, H, dtype=dtype)
    A_log = torch.log(torch.empty(H).uniform_(1, 16)).to(dtype)
    dt_bias = torch.randn(H * K, dtype=dtype) * 0.5
    return q, k, v, graw, beta, A_log, dt_bias


def gated_ref_inputs(q, k, graw, A_log, dt_bias, lower_bound):
    g = ft.kda_gate(graw.double(), A_log.double(), dt_bias.double(), lower_bound)
    qn = F.normalize(q.double(), dim=-1, eps=0) if False else q.double() * torch.rsqrt((q.double() ** 2).sum(-1, keepdim=True) + 1e-6)
    kn = k.double() * torch.rsqrt((k.double() ** 2).sum(-1, keepdim=True) + 1e-6)
    return qn, kn, g


@pytest.mark.parametrize("lower_bound", [-5.0, None])
@pytest.mark.parametrize("mode,chunk", [("chunk", 16), ("chunk", 32), ("chunk", 64), ("recurrent", None)])
def test_kda_fp64_matches_reference(mode, chunk, lower_bound):
    if lower_bound is None and chunk == 64:
        pytest.skip("unbounded gate with a 64 chunk can overflow by design (fla uses 16 there too)")
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(dtype=torch.float64)
    S0 = torch.randn(2, 3, 16, 12, dtype=torch.float64)
    o, S = ft.chunk_kda(q, k, v, graw, beta, initial_state=S0, output_final_state=True, use_qk_l2norm_in_kernel=True,
                        use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, safe_gate=lower_bound is not None,
                        lower_bound=lower_bound, chunk_size=chunk, mode=mode)
    qn, kn, g = gated_ref_inputs(q, k, graw, A_log, dt_bias, lower_bound)
    o_ref, S_ref = ref_recurrent_kda(qn, kn, v, g, beta, 16 ** -0.5, S0)
    assert (o - o_ref).abs().max() / o_ref.abs().max() < 1e-10
    assert (S - S_ref).abs().max() / S_ref.abs().max() < 1e-10


def test_kda_fp32_close_to_fp64():
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(T=300, K=32, V=32)
    o, S = ft.chunk_kda(q, k, v, graw, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
                        use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, safe_gate=True, lower_bound=-5.0)
    qn, kn, g = gated_ref_inputs(q, k, graw, A_log, dt_bias, -5.0)
    o_ref, S_ref = ref_recurrent_kda(qn, kn, v, g, beta, 32 ** -0.5)
    rel = (o.double() - o_ref).norm() / o_ref.norm()
    assert rel < 1e-5, rel
    assert ((S.double() - S_ref).norm() / S_ref.norm()) < 1e-5


def test_kda_state_chaining():
    """prefill(0:T1) + continue(T1:T) == one pass (incl. single-token decode steps)."""
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(dtype=torch.float64, T=70)
    kw = dict(use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, safe_gate=True,
              lower_bound=-5.0, output_final_state=True)
    o_full, S_full = ft.chunk_kda(q, k, v, graw, beta, **kw)
    o1, S1 = ft.chunk_kda(q[:, :50], k[:, :50], v[:, :50], graw[:, :50], beta[:, :50], **kw)
    outs, S = [o1], S1
    for t in range(50, 70):
        o_t, S = ft.chunk_kda(q[:, t:t + 1], k[:, t:t + 1], v[:, t:t + 1], graw[:, t:t + 1], beta[:, t:t + 1],
                              initial_state=S, **kw)
        outs.append(o_t)
    assert torch.allclose(torch.cat(outs, 1), o_full, atol=1e-11, rtol=0)
    assert torch.allclose(S, S_full, atol=1e-11, rtol=0)


def test_kda_gradcheck():
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(B=1, T=20, H=2, K=4, V=3, dtype=torch.float64)
    A_log = A_log[:2]
    dt_bias = dt_bias[:8]
    for x in (q, k, v, graw, beta, A_log, dt_bias):
        x.requires_grad_(True)
    f = lambda q, k, v, g, b, a, d: ft.chunk_kda(q, k, v, g, b, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                                                 A_log=a, dt_bias=d, safe_gate=True, lower_bound=-5.0, chunk_size=8,
                                                 mode="chunk")[0]
    assert torch.autograd.gradcheck(f, (q, k, v, graw, beta, A_log, dt_bias), eps=1e-6, atol=1e-6)


def test_kda_fp32_grads_finite_long_decay():
    """Strong decay over long chunks: no inf/NaN in backward (masked exp positions)."""
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(T=256, K=32, V=32)
    graw = graw + 20  # gate near lower bound -> decay ~ e^{-5} per step
    for x in (q, k, v, graw, beta):
        x.requires_grad_(True)
    o, _ = ft.chunk_kda(q, k, v, graw, beta, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log,
                       dt_bias=dt_bias, safe_gate=True, lower_bound=-5.0)
    o.square().sum().backward()
    for x in (q, k, v, graw, beta):
        assert torch.isfinite(x.grad).all()
    qn, kn, g = gated_ref_inputs(q.detach(), k.detach(), graw.detach(), A_log, dt_bias, -5.0)
    o_ref, _ = ref_recurrent_kda(qn, kn, v.detach(), g, beta.detach(), 32 ** -0.5)
    assert ((o.detach().double() - o_ref).norm() / o_ref.norm()) < 1e-5


def _load_fla_naive(rel):
    root = os.environ.get("FLA_SRC")
    if not root:
        pytest.skip("FLA_SRC not set")
    path = Path(root) / rel
    spec = importlib.util.spec_from_file_location(path.stem + "_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kda_matches_fla_naive_reference():
    mod = _load_fla_naive("fla/ops/kda/naive.py")
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(T=128, K=32, V=32)
    qn, kn, g = (x.float() for x in gated_ref_inputs(q, k, graw, A_log, dt_bias, -5.0))
    o_ref, S_ref = mod.naive_recurrent_kda(qn, kn, v, g, beta, output_final_state=True)
    o, S = ft.chunk_kda(q, k, v, graw, beta, output_final_state=True, use_qk_l2norm_in_kernel=True,
                        use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, safe_gate=True, lower_bound=-5.0)
    assert ((o - o_ref).norm() / o_ref.norm()) < 1e-5
    assert ((S - S_ref).norm() / S_ref.norm()) < 1e-5


def test_simple_gla_matches_fla_naive_reference():
    mod = _load_fla_naive("fla/ops/simple_gla/naive.py")
    B, T, H, K, V = 2, 90, 3, 16, 8
    q, k, v = torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)
    g = -torch.rand(B, T, H) * 0.5
    o_ref, S_ref = mod.naive_recurrent_simple_gla(q, k, v, g, output_final_state=True)
    o, S = ft.chunk_simple_gla(q, k, v, g=g, output_final_state=True, chunk_size=32)
    assert ((o - o_ref).norm() / o_ref.norm()) < 1e-5
    assert ((S - S_ref).norm() / S_ref.norm()) < 1e-5
    o2, S2 = ft.fused_recurrent_simple_gla(q[:, :1], k[:, :1], v[:, :1], g=g[:, :1], output_final_state=True)
    o2b, _ = ft.chunk_simple_gla(q[:, :1], k[:, :1], v[:, :1], g=g[:, :1])
    assert torch.allclose(o2, o2b)


def test_short_convolution_matches_conv1d_and_cache():
    D, W = 6, 4
    conv = ft.ShortConvolution(D, W, activation="silu").double()
    x = torch.randn(2, 11, D, dtype=torch.float64)
    ref = F.silu(F.conv1d(F.pad(x.transpose(1, 2), (W - 1, 0)), conv.weight, groups=D)).transpose(1, 2)
    y, cache = conv(x, output_final_state=True)
    assert torch.allclose(y, ref, atol=1e-12)
    # prefill 7 + decode 4 single steps with the in-place cache == one pass
    y1, c = conv(x[:, :7], output_final_state=True)
    ys = [y1]
    for t in range(7, 11):
        yt, c = conv(x[:, t:t + 1], cache=c, output_final_state=True)
        ys.append(yt)
    assert torch.allclose(torch.cat(ys, 1), ref, atol=1e-12)
    assert torch.allclose(c, cache, atol=0)


def test_gated_rmsnorm():
    n = ft.FusedRMSNormGated(8, eps=1e-6, activation="sigmoid").double()
    with torch.no_grad():
        n.weight.uniform_(0.5, 1.5)
    x, g = torch.randn(3, 5, 8, dtype=torch.float64), torch.randn(3, 5, 8, dtype=torch.float64)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * n.weight * torch.sigmoid(g)
    assert torch.allclose(n(x, g), ref, atol=1e-12)


def test_varlen_matches_separate_sequences():
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(B=1, T=90, dtype=torch.float64)
    kw = dict(use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias, safe_gate=True,
              lower_bound=-5.0, output_final_state=True)
    cu = torch.tensor([0, 33, 90])
    o, S = ft.chunk_kda(q, k, v, graw, beta, cu_seqlens=cu, **kw)
    o1, S1 = ft.chunk_kda(q[:, :33], k[:, :33], v[:, :33], graw[:, :33], beta[:, :33], **kw)
    o2, S2 = ft.chunk_kda(q[:, 33:], k[:, 33:], v[:, 33:], graw[:, 33:], beta[:, 33:], **kw)
    assert torch.allclose(o, torch.cat([o1, o2], 1), atol=1e-12) and torch.allclose(S, torch.cat([S1, S2], 0), atol=1e-12)
    conv = ft.ShortConvolution(6, 4).double()
    x = torch.randn(1, 90, 6, dtype=torch.float64)
    y, c = conv(x, cu_seqlens=cu, output_final_state=True)
    y1, c1 = conv(x[:, :33], output_final_state=True)
    y2, c2 = conv(x[:, 33:], output_final_state=True)
    assert torch.allclose(y, torch.cat([y1, y2], 1)) and torch.allclose(c, torch.cat([c1, c2], 0))


def test_shim_registers_fla():
    import sys
    from ming_tiny import fla_shim
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "fla" or k.startswith("fla.")}
    try:
        assert fla_shim.install(force=True)
        from fla.modules import ShortConvolution  # noqa: F401
        from fla.ops.kda import chunk_kda
        from fla.ops.simple_gla.chunk import chunk_simple_gla  # noqa: F401
        from fla.ops.utils.index import prepare_cu_seqlens_from_mask
        assert chunk_kda is ft.chunk_kda
        assert prepare_cu_seqlens_from_mask(torch.tensor([[1, 1, 0], [1, 1, 1]])).tolist() == [0, 2, 5]
    finally:
        for k in [k for k in list(sys.modules) if k == "fla" or k.startswith("fla.")]:
            sys.modules.pop(k)
        sys.modules.update(saved)


def test_block_schur_inverse_matches_solve():
    L = torch.randn(3, 5, 16, 16, dtype=torch.float64).tril(-1) * 0.3
    eye = torch.eye(16, dtype=torch.float64)
    ref = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False, unitriangular=True)
    assert torch.allclose(ft._tri_inverse_unit_lower(L), ref, atol=1e-12)
    L7 = L[..., :7, :7]
    ref7 = torch.linalg.solve_triangular(torch.eye(7, dtype=torch.float64) + L7, torch.eye(7, dtype=torch.float64).expand_as(L7),
                                         upper=False, unitriangular=True)
    assert torch.allclose(ft._tri_inverse_unit_lower(L7), ref7, atol=1e-12)


def test_kda_large_grad_finite_default_chunk():
    q, k, v, graw, beta, A_log, dt_bias = make_inputs(T=128, K=32, V=32)
    graw = graw + 20
    for x in (q, k, v, graw):
        x.requires_grad_(True)
    o, _ = ft.chunk_kda(q, k, v, graw, beta, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log,
                       dt_bias=dt_bias, safe_gate=True, lower_bound=-5.0)
    (o * 1e15).sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q, k, v, graw))


def test_upcast_linear_bitwise_and_saves_bf16():
    from ming_tiny.storage import mark_bf16_linear
    lin = torch.nn.Linear(64, 32, bias=False)
    w = lin.weight.data.to(torch.bfloat16)
    ref = torch.nn.Linear(64, 32, bias=False)
    ref.weight.data = w.float()
    ref.weight.requires_grad_(False)
    lin.weight = torch.nn.Parameter(w, requires_grad=False)
    mark_bf16_linear(lin)
    x = torch.randn(5, 64, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append((tuple(t.shape), t.dtype)) or t, lambda t: t):
        y = lin(x)
    y.square().sum().backward()
    ref(x2).square().sum().backward()
    assert torch.equal(y, ref(x2)) and torch.equal(x.grad, x2.grad)
    assert ((32, 64), torch.bfloat16) in saved and ((32, 64), torch.float32) not in saved
