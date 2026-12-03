"""The sort+slice MoE training path must be bitwise equal to the upstream mask loop (fwd and grads)."""
import copy
import os

import pytest
import torch

os.environ.setdefault("MING_FLA_BACKEND", "torch")

from ming_tiny.configuration_bailing_moe_v3 import BailingMoeV3Config  # noqa: E402
from ming_tiny.modeling_bailing_moe_v3 import BailingMoeV3SparseMoeBlock  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1])
def test_sorted_equals_mask_loop(seed):
    torch.manual_seed(seed)
    cfg = BailingMoeV3Config(hidden_size=64, moe_intermediate_size=32, num_experts=16, num_experts_per_tok=4,
                             num_shared_experts=1, n_group=1, topk_group=1)
    a = BailingMoeV3SparseMoeBlock(cfg).float().train()
    for p in a.parameters():
        torch.nn.init.normal_(p, std=0.05)
    b = copy.deepcopy(a)
    b.train_moe_sorted = True
    x = torch.randn(2, 7, 64)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, _ = a(xa)
    yb, _ = b(xb)
    assert torch.equal(ya, yb)
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)
    assert torch.equal(xa.grad, xb.grad)
    idle = 0
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        if pb.grad is None:
            idle += 1  # an expert that got no token: upstream gives it a zero grad, sorted gives none
            assert n.startswith("experts.") and (pa.grad is None or not pa.grad.any())
        else:
            assert torch.equal(pa.grad, pb.grad), n
