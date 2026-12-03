"""restore_fp32_buffers: buffers absent from the checkpoint and built in bf16 (torch_dtype=bf16 load) are rebuilt
exactly as an fp32 load builds them."""
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import PretrainedConfig, PreTrainedModel

from ming_tiny.storage import restore_fp32_buffers


class _Cfg(PretrainedConfig):
    model_type = "ming_buf_test"


class _Net(PreTrainedModel):
    config_class = _Cfg

    def __init__(self, config):
        super().__init__(config)
        self.proj = nn.Linear(8, 8)
        self.register_buffer("window", torch.hann_window(1000))            # persistent, not in the checkpoint
        self.register_buffer("scale", torch.linspace(0, 1, 77), persistent=False)


def test_restore_fp32_buffers(tmp_path):
    ref = _Net(_Cfg())
    save_file({"proj.weight": ref.proj.weight.detach().to(torch.bfloat16).contiguous(),
               "proj.bias": ref.proj.bias.detach().contiguous()}, str(tmp_path / "model.safetensors"))
    orig = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        m = _Net(_Cfg())
    finally:
        torch.set_default_dtype(orig)
    for b in m.buffers():
        b.data = b.data.float()
    assert not torch.equal(m.window, ref.window)          # the defect: bf16 rounding survives .float()
    done = restore_fp32_buffers(m, str(tmp_path))
    assert sorted(done) == ["scale", "window"]
    assert m.window.dtype == torch.float32 and torch.equal(m.window, ref.window)
    assert torch.equal(m.scale, ref.scale)
