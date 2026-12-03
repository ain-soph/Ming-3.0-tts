# Pure-PyTorch fallback for the fla-core pieces used by the Ming-3.0 LingV3 backbone.
#
# fla-core ships these as Triton kernels, which only run on CUDA. This module implements the same math with plain
# torch ops so the model runs (and trains) on Apple MPS, CPU, or CUDA without Triton:
#   - chunk_kda / fused_recurrent_kda  (Kimi Delta Attention, incl. the in-kernel gate, q/k L2 norm, lower bound)
#   - ShortConvolution                 (causal depthwise conv1d + SiLU, with the decode cache layout of fla)
#   - FusedRMSNormGated                (RMSNorm * weight * act(gate))
#   - chunk_simple_gla / fused_recurrent_simple_gla (scalar-gated linear attention, used by Ming audio models)
#
# All arithmetic is done in float32 (or float64 if the inputs are float64); outputs are cast back to the input dtype
# like the Triton kernels do. The chunked KDA path uses the same chunked delta-rule algebra as fla's naive reference
# (fla/ops/kda/naive.py) but is vectorised over chunks and numerically safe for autograd: every exp() argument is
# <= 0 or bounded by half the chunk's gate span (reference point in the middle of the chunk), so no inf/NaN appears
# in masked positions during backward. Select it with MING_FLA_BACKEND=torch (auto: used only when fla is missing).
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "tensor_cache", "ShortConvolution", "FusedRMSNormGated", "chunk_kda", "fused_recurrent_kda", "kda_gate",
    "chunk_simple_gla", "fused_recurrent_simple_gla",
]


def tensor_cache(fn):
    return fn


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


# ----------------------------------------------------------------------------------------------------------------------
# Short causal convolution


class ShortConvolution(nn.Conv1d):
    """Drop-in for fla.modules.ShortConvolution (depthwise causal conv1d, optional SiLU).

    Cache layout matches fla: ``[N, D, W]`` holding the last ``W`` (pre-activation) inputs, oldest first; it is updated
    in place when given. ``cu_seqlens`` (varlen packing) is not supported.
    """

    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False, activation: str | None = "silu",
                 backend: str | None = None, device=None, dtype=None, **kwargs):
        super().__init__(in_channels=hidden_size, out_channels=hidden_size, kernel_size=kernel_size,
                         groups=hidden_size, bias=bias, padding=0, device=device, dtype=dtype)
        if activation is not None and activation not in ("silu", "swish"):
            raise ValueError(f"Activation `{activation}` not supported.")
        self.hidden_size = hidden_size
        self.activation = activation
        self.backend = "torch"

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, mask: torch.Tensor | None = None,
                cache: torch.Tensor | None = None, output_final_state: bool = False,
                cu_seqlens: torch.LongTensor | None = None, **kwargs):
        if cu_seqlens is not None:   # varlen packing (B == 1): run each segment with its own cache row
            if x.shape[0] != 1:
                raise ValueError("cu_seqlens requires batch size 1")
            bounds = cu_seqlens.tolist()
            ys, caches = [], []
            for i in range(len(bounds) - 1):
                seg = x[:, bounds[i]:bounds[i + 1]]
                c = cache[i:i + 1] if cache is not None else None
                y_i, c_i = self.forward(seg, residual=None if residual is None else residual[:, bounds[i]:bounds[i + 1]],
                                        cache=c, output_final_state=output_final_state)
                ys.append(y_i)
                caches.append(c_i)
            y = torch.cat(ys, dim=1)
            new_cache = None
            if output_final_state or cache is not None:
                new_cache = cache if cache is not None else torch.cat(caches, dim=0)
            return y, new_cache
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        B, T, D = x.shape
        W = self.kernel_size[0]
        cdt = _compute_dtype(x)
        xt = x.transpose(1, 2).to(cdt)                                        # [B, D, T]
        hist = cache[..., 1:].to(cdt) if cache is not None else xt.new_zeros(B, D, W - 1)
        y = F.conv1d(torch.cat([hist, xt], dim=-1), self.weight.to(cdt),
                     None if self.bias is None else self.bias.to(cdt), groups=D)  # [B, D, T]
        if self.activation is not None:
            y = F.silu(y)
        y = y.transpose(1, 2).to(x.dtype)
        if residual is not None:
            y = y + residual
        new_cache = None
        if output_final_state or cache is not None:
            prev = cache.to(cdt) if cache is not None else xt.new_zeros(B, D, W)
            buf = torch.cat([prev, xt], dim=-1)[..., -W:]
            if cache is not None:
                with torch.no_grad():
                    cache.copy_(buf.to(cache.dtype))
                new_cache = cache
            else:
                new_cache = buf.to(x.dtype).contiguous()
        return y, new_cache


# ----------------------------------------------------------------------------------------------------------------------
# Gated RMSNorm


class FusedRMSNormGated(nn.Module):
    """Drop-in for fla.modules.FusedRMSNormGated: ``rmsnorm(x) * weight * act(g)`` with act in {sigmoid, swish}."""

    def __init__(self, hidden_size: int, elementwise_affine: bool = True, eps: float = 1e-5,
                 activation: str = "swish", device=None, dtype=None):
        super().__init__()
        if activation not in ("swish", "silu", "sigmoid"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.activation = activation
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, g: torch.Tensor, residual: torch.Tensor | None = None,
                prenorm: bool = False, residual_in_fp32: bool = False):
        cdt = _compute_dtype(x)
        xf = x.to(cdt)
        if residual is not None:
            xf = xf + residual.to(cdt)
        res_out = xf
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.to(cdt)
        gf = g.to(cdt)
        y = y * (torch.sigmoid(gf) if self.activation == "sigmoid" else F.silu(gf))
        y = y.to(x.dtype)
        if prenorm:
            return y, (res_out if residual_in_fp32 else res_out.to(x.dtype))
        return y


# ----------------------------------------------------------------------------------------------------------------------
# Kimi Delta Attention


def kda_gate(g: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor | None = None,
             lower_bound: float | None = None) -> torch.Tensor:
    """fla KDA in-kernel gate. ``g`` is ``[..., H, K]``. Returns the per-step log decay (<= 0) in float32/64."""
    H = g.shape[-2]
    cdt = _compute_dtype(g)
    g = g.to(cdt)
    if dt_bias is not None:
        g = g + dt_bias.to(cdt).view(H, -1)
    a = A_log.to(cdt).view(H, 1).exp()
    if lower_bound is None:
        return -a * F.softplus(g)
    return lower_bound * torch.sigmoid(a * g)


def _unit_lower_inv_pow2(M: torch.Tensor) -> torch.Tensor:
    """Exact block-Schur inverse of a unit lower-triangular [..., n, n] matrix, n a power of two (batched matmuls only):
    [[A, 0], [C, D]]^-1 = [[A^-1, 0], [-D^-1 C A^-1, D^-1]], both halves inverted in one recursive call."""
    n = M.shape[-1]
    if n == 1:
        return torch.ones_like(M)
    h = n // 2
    inv = _unit_lower_inv_pow2(torch.stack([M[..., :h, :h], M[..., h:, h:]]))
    iA, iD = inv[0], inv[1]
    low = -(iD @ M[..., h:, :h] @ iA)
    top = torch.cat([iA, torch.zeros_like(iA)], dim=-1)
    return torch.cat([top, torch.cat([low, iD], dim=-1)], dim=-2)


def _tri_inverse_unit_lower(L: torch.Tensor) -> torch.Tensor:
    """(I + L)^-1 for strictly lower-triangular L of shape [..., n, n] (autograd-safe, MPS-friendly)."""
    n = L.shape[-1]
    eye = torch.eye(n, dtype=L.dtype, device=L.device)
    if n & (n - 1) == 0:
        return _unit_lower_inv_pow2(eye + L)
    rows = []
    for i in range(n):   # forward substitution for non power-of-two sizes
        r = eye[i].expand(L.shape[:-2] + (n,))
        if i:
            r = r - torch.einsum("...j,...jk->...k", L[..., i, :i], torch.stack(rows, dim=-2))
        rows.append(r)
    return torch.stack(rows, dim=-2)


def _kda_recurrent(q, k, v, g, beta, S):
    """Token-by-token delta rule (all inputs already gated / normed / scaled, compute dtype). q,k,g [B,T,H,K]."""
    T = q.shape[1]
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None]
        kv = (k[:, t, :, :, None] * S).sum(-2)                                   # [B, H, V]
        S = S + (beta[:, t, :, None] * k[:, t])[..., None] * (v[:, t] - kv)[..., None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(outs, dim=1), S


def _kda_chunked(q, k, v, g, beta, S, BT: int):
    """Chunked delta rule. Inputs [B,T,H,*] in compute dtype, T % BT == 0. Returns o [B,T,H,V], final S."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    N = T // BT
    r = lambda x: x.reshape(B, N, BT, H, *x.shape[3:]).transpose(2, 3).transpose(1, 2)  # -> [B, H, N, BT, ...]
    q, k, v, g = r(q), r(k), r(v), r(g)
    beta = beta.reshape(B, N, BT, H).permute(0, 3, 1, 2)                         # [B, H, N, BT]
    gc = g.cumsum(-2)                                                           # [B, H, N, BT, K]
    ref = gc[..., BT // 2: BT // 2 + 1, :]                                      # mid-chunk reference
    k_pos = k * (gc - ref).exp()       # k_c e^{gc_c - ref}
    k_neg = k * (ref - gc).exp()       # k_i e^{ref - gc_i}
    q_pos = q * (gc - ref).exp()
    strict = torch.ones(BT, BT, dtype=torch.bool, device=q.device).tril(-1)
    incl = torch.ones(BT, BT, dtype=torch.bool, device=q.device).tril(0)
    Akk = (k_pos @ k_neg.transpose(-1, -2)).masked_fill(~strict, 0)              # [B,H,N,BT,BT], c > i
    Aqk = (q_pos @ k_neg.transpose(-1, -2)).masked_fill(~incl, 0)                # j <= c
    Tinv = _tri_inverse_unit_lower(beta[..., :, None] * Akk) * beta[..., None, :]  # (I + Lb)^-1 diag(beta)
    w = Tinv @ (gc.exp() * k)                                                   # [B,H,N,BT,K]
    u = Tinv @ v                                                                # [B,H,N,BT,V]
    qg = q * gc.exp()
    glast = gc[..., -1, :]                                                      # [B,H,N,K]
    kdec = k * (glast[..., None, :] - gc).exp()                                 # [B,H,N,BT,K]
    outs = []
    for n in range(N):
        vn = u[:, :, n] - w[:, :, n] @ S                                        # [B,H,BT,V]
        outs.append(qg[:, :, n] @ S + Aqk[:, :, n] @ vn)
        S = S * glast[:, :, n].exp()[..., None] + kdec[:, :, n].transpose(-1, -2) @ vn
    o = torch.stack(outs, dim=2)                                                # [B,H,N,BT,V]
    o = o.permute(0, 2, 3, 1, 4).reshape(B, T, H, V)
    return o, S


def chunk_kda(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
              scale: float | None = None, initial_state: torch.Tensor | None = None,
              output_final_state: bool = False, use_qk_l2norm_in_kernel: bool = False,
              use_gate_in_kernel: bool = False, cu_seqlens: torch.LongTensor | None = None,
              A_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None, safe_gate: bool = False,
              lower_bound: float | None = None, chunk_size: int | None = None, mode: str = "auto", **kwargs):
    """Torch KDA. Shapes as fla: q,k,g [B,T,H,K], v [B,T,H,V], beta [B,T,H], state [B,H,K,V].

    mode: "auto" (recurrent for T <= 4, else chunked), "chunk", "recurrent". All modes compute the same function.
    chunk_size defaults to 16: with the bounded gate every intra-chunk exponent stays within +-40 in float32.
    """
    if cu_seqlens is not None:   # varlen packing (B == 1): independent sequences, one state row each
        if q.shape[0] != 1:
            raise ValueError("cu_seqlens requires batch size 1")
        bounds = cu_seqlens.tolist()
        outs, states = [], []
        for i in range(len(bounds) - 1):
            sl = slice(bounds[i], bounds[i + 1])
            o_i, s_i = chunk_kda(q[:, sl], k[:, sl], v[:, sl], g[:, sl], beta[:, sl], scale=scale,
                                 initial_state=None if initial_state is None else initial_state[i:i + 1],
                                 output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                 use_gate_in_kernel=use_gate_in_kernel, A_log=A_log, dt_bias=dt_bias,
                                 safe_gate=safe_gate, lower_bound=lower_bound, chunk_size=chunk_size, mode=mode)
            outs.append(o_i)
            states.append(s_i)
        return torch.cat(outs, dim=1), (torch.cat(states, dim=0) if output_final_state else None)
    if safe_gate and use_gate_in_kernel and lower_bound is None:
        raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
    out_dtype = v.dtype
    cdt = _compute_dtype(v)
    B, T, H, K = q.shape
    if v.shape[2] != H:
        raise NotImplementedError("fla_torch.chunk_kda: grouped value heads are not supported")
    q, k, v, beta = q.to(cdt), k.to(cdt), v.to(cdt), beta.to(cdt)
    g = kda_gate(g, A_log, dt_bias, lower_bound) if use_gate_in_kernel else g.to(cdt)
    if use_qk_l2norm_in_kernel:
        q, k = _l2norm(q), _l2norm(k)
    q = q * (K ** -0.5 if scale is None else scale)
    V = v.shape[-1]
    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.to(cdt)
    if mode == "recurrent" or (mode == "auto" and T <= 4):
        o, S = _kda_recurrent(q, k, v, g, beta, S)
    else:
        if chunk_size is None:
            # 16: every intra-chunk exponent stays within +-|lower_bound| * 8 = 40 (fp32-safe also for large
            # upstream gradients; 32 overflowed d(k_pos) at grad scale 1e5 in agy's CPU check).
            chunk_size = 16
        BT = chunk_size
        pad = (-T) % BT
        if pad:   # padded steps: no decay (g=0), no write (k=0, beta=0), no read (q=0)
            zp = lambda x: F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad))
            q, k, v, g = zp(q), zp(k), zp(v), zp(g)
            beta = F.pad(beta, (0, 0, 0, pad))
        o, S = _kda_chunked(q, k, v, g, beta, S, BT)
        o = o[:, :T]
    return o.to(out_dtype), (S if output_final_state else None)


def fused_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                        use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, cu_seqlens=None, A_log=None,
                        dt_bias=None, lower_bound=None, **kwargs):
    return chunk_kda(q, k, v, g, beta, scale=scale, initial_state=initial_state,
                     output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                     use_gate_in_kernel=use_gate_in_kernel, cu_seqlens=cu_seqlens, A_log=A_log, dt_bias=dt_bias,
                     lower_bound=lower_bound, mode="recurrent")


# ----------------------------------------------------------------------------------------------------------------------
# Simple GLA (scalar per-head decay, no delta rule): S_t = e^{g_t} S_{t-1} + k_t^T v_t ; o_t = q_t S_t


def chunk_simple_gla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor | None = None,
                     scale: float | None = None, initial_state: torch.Tensor | None = None,
                     output_final_state: bool = False, cu_seqlens: torch.LongTensor | None = None,
                     chunk_size: int = 64, g_gamma: torch.Tensor | None = None, **kwargs):
    """Torch simple_gla. q,k [B,T,H,K], v [B,T,H,V], g [B,T,H] (log decay) or g_gamma [H] (constant log decay)."""
    if cu_seqlens is not None:
        raise NotImplementedError("fla_torch.chunk_simple_gla: cu_seqlens is not supported")
    out_dtype = v.dtype
    cdt = _compute_dtype(v)
    B, T, H, K = q.shape
    V = v.shape[-1]
    q, k, v = q.to(cdt), k.to(cdt), v.to(cdt)
    if g is None:
        g = (g_gamma.to(cdt).view(1, 1, H).expand(B, T, H) if g_gamma is not None
             else q.new_zeros(B, T, H))
    g = g.to(cdt)
    q = q * (K ** -0.5 if scale is None else scale)
    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.to(cdt)
    BT = chunk_size
    pad = (-T) % BT
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v))
        g = F.pad(g, (0, 0, 0, pad))
    N = (T + pad) // BT
    qc = q.reshape(B, N, BT, H, K).permute(0, 3, 1, 2, 4)
    kc = k.reshape(B, N, BT, H, K).permute(0, 3, 1, 2, 4)
    vc = v.reshape(B, N, BT, H, V).permute(0, 3, 1, 2, 4)
    gc = g.reshape(B, N, BT, H).permute(0, 3, 1, 2).cumsum(-1)                  # [B,H,N,BT]
    incl = torch.ones(BT, BT, dtype=torch.bool, device=q.device).tril(0)
    diff = (gc[..., :, None] - gc[..., None, :]).masked_fill(~incl, 0)          # <= 0 on the kept triangle
    A = (qc @ kc.transpose(-1, -2)) * diff.exp()
    A = A.masked_fill(~incl, 0)
    glast = gc[..., -1]                                                          # [B,H,N]
    outs = []
    for n in range(N):
        outs.append((qc[:, :, n] * gc[:, :, n, :, None].exp()) @ S + A[:, :, n] @ vc[:, :, n])
        S = S * glast[:, :, n].exp()[..., None, None] + \
            (kc[:, :, n] * (glast[:, :, n, None] - gc[:, :, n]).exp()[..., None]).transpose(-1, -2) @ vc[:, :, n]
    o = torch.stack(outs, dim=2).permute(0, 2, 3, 1, 4).reshape(B, N * BT, H, V)[:, :T]
    return o.to(out_dtype), (S if output_final_state else None)


def fused_recurrent_simple_gla(q, k, v, g=None, scale=None, initial_state=None, output_final_state=False,
                               cu_seqlens=None, g_gamma=None, **kwargs):
    return chunk_simple_gla(q, k, v, g=g, scale=scale, initial_state=initial_state,
                            output_final_state=output_final_state, cu_seqlens=cu_seqlens, g_gamma=g_gamma,
                            chunk_size=max(1, min(64, q.shape[1])))
