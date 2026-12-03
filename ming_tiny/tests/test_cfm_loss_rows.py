"""fm.CFM loss_rows (shape bucketing): padded rows that duplicate real rows leave the loss and the gradients."""
import torch
from torch import nn

from fm.CFM import CFM


class _Head(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.lin = nn.Linear(3 * d + 1, d)

    def forward(self, x, t, c, latent_history, mask):
        return self.lin(torch.cat([x, c, latent_history, t[:, None, None].expand(-1, x.shape[1], 1)], -1))


def _run(cfm, cond, tgt, hist, mask, x0, t, **kw):
    rand = (lambda *a, **k: t)
    orig_randn_like, orig_rand = torch.randn_like, torch.rand
    torch.randn_like, torch.rand = (lambda x, *a, **k: x0), rand
    try:
        return cfm(cond=cond, target=tgt, latent_history=hist, mask=mask, patch_size=1, reduction="sum_and_count", **kw)
    finally:
        torch.randn_like, torch.rand = orig_randn_like, orig_rand


def test_loss_rows_equals_unpadded():
    torch.manual_seed(0)
    n, q, d = 5, 8, 8
    cfm = CFM(_Head(d))
    cond, tgt, hist = torch.randn(n, 1, d), torch.randn(n, 1, d), torch.randn(n, 1, d)
    mask = torch.ones(n, 1, dtype=torch.long)
    mask[2] = 0
    x0, t = torch.randn(n, 1, d), torch.rand(n)
    s0, c0 = _run(cfm, cond, tgt, hist, mask, x0, t)
    s0.backward()
    g0 = [p.grad.clone() for p in cfm.parameters()]
    cfm.zero_grad()
    dup = torch.arange(q - n) % n
    cat = lambda x: torch.cat([x, x[dup]])
    s1, c1 = _run(cfm, cat(cond), cat(tgt), cat(hist), cat(mask), cat(x0), cat(t), loss_rows=n)
    s1.backward()
    assert c1 == c0 == 4 * d
    torch.testing.assert_close(s1, s0, rtol=0, atol=1e-6)
    for a, b in zip(g0, (p.grad for p in cfm.parameters())):
        torch.testing.assert_close(b, a, rtol=1e-6, atol=1e-7)
