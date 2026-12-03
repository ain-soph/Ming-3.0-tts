"""DenseSFT batch_inputs: one embedding + one linear_proj_audio call per batch gives the same LLM inputs and gradients
as the per-row path (float64, so only the math is compared). Run: python sft/tests/test_batch_inputs.py (repo root)."""
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sft.model import DenseSFT  # noqa: E402


class _Aggregator(nn.Module):   # mixes the frames inside a patch, never across patches (like the real Aggregator)
    def __init__(self, patch, dim, hidden):
        super().__init__()
        self.inp = nn.Linear(dim, hidden)
        self.mix = nn.Linear(patch * hidden, patch * hidden)

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        return self.mix(h.flatten(1)).view_as(h)


class _Net(nn.Module):
    def __init__(self, vocab=50, patch=2, dim=3, hidden=6):
        super().__init__()
        self.patch_size, self.latent_dim = patch, dim
        self.embed = nn.Embedding(vocab, hidden)
        self.linear_proj_audio = _Aggregator(patch, dim, hidden)
        self.spk_head = nn.Linear(192, hidden)

    def get_input_embeddings(self):
        return self.embed


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    items = []
    for length, ref, spk in ((11, 3, True), (7, 0, False), (14, 2, True), (9, 0, True)):
        n = 3 + length % 3
        start = length
        ids = torch.randint(0, 50, (start + n,), generator=g).tolist()
        reference = torch.randn(ref * 2, 3, generator=g, dtype=torch.float64) if ref else None
        target = torch.randn(n * 2, 3, generator=g, dtype=torch.float64)
        speaker = torch.randn(192, generator=g, dtype=torch.float64) if spk else None
        items.append((ids, speaker, [1], reference, start - ref, target, start))
    speaker_zero = torch.zeros(192, dtype=torch.float64)   # the masked (condition-dropout) speaker
    items.append((torch.randint(0, 50, (8,), generator=g).tolist(), speaker_zero, [0], None, 5,
                  torch.randn(6, 3, generator=g, dtype=torch.float64), 5))
    return items


def _inputs_and_grads(model, items, batched, bucket):
    model.zero_grad(set_to_none=True)
    model.shape_bucket = bucket
    if batched:
        x = model._batch_inputs(items)
    else:
        x = pad_sequence([model._row_inputs(*it) for it in items], batch_first=True)
        if bucket and x.size(1) % bucket:
            x = F.pad(x, (0, 0, 0, (-x.size(1)) % bucket))
    w = torch.linspace(-1, 1, x.numel(), dtype=x.dtype).view_as(x)
    (x * w).sum().backward()
    return x.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_batch_inputs_match_rows():
    torch.manual_seed(0)
    model = DenseSFT(_Net().double(), '.', shape_bucket=0)
    items = _batch()
    for bucket, embed_bucket in ((0, 1), (4, 8), (16, 256)):
        model.embed_bucket = embed_bucket
        x0, g0 = _inputs_and_grads(model, items, False, bucket)
        x1, g1 = _inputs_and_grads(model, items, True, bucket)
        assert x0.shape == x1.shape, (x0.shape, x1.shape)
        assert torch.allclose(x0, x1, rtol=0, atol=1e-12), float((x0 - x1).abs().max())
        assert set(g0) == set(g1)
        for n in g0:
            assert torch.allclose(g0[n], g1[n], rtol=0, atol=1e-12), (n, float((g0[n] - g1[n]).abs().max()))


if __name__ == '__main__':
    test_batch_inputs_match_rows()
    print('ok')
