"""Group-wise asymmetric integer quantization of KV tensors along the head dimension.

Payload accounting is exact: int8 stores one byte per element, int4 packs two elements per byte;
each group carries an fp16 scale and an fp16 zero point (4 bytes)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

BITS = {"bf16": 16, "int8": 8, "int4": 4}

@dataclass
class QTensor:
    data: torch.Tensor            # uint8 payload (packed for int4) or the bf16 tensor itself
    scale: torch.Tensor | None    # fp16 [..., n_groups]
    zero: torch.Tensor | None
    shape: tuple
    bits: int
    group: int

    @property
    def nbytes(self) -> int:
        if self.bits == 16:
            return self.data.numel() * 2
        return self.data.numel() + self.scale.numel() * 2 + self.zero.numel() * 2

def quantize(x: torch.Tensor, fidelity: str, group: int = 64) -> QTensor:
    bits = BITS[fidelity]
    if bits == 16:
        # unquantized: sent in the model's native 16-bit format (bf16 on the wire, 2 bytes/element);
        # kept bit-exact here so that full relay reproduces the single-pass computation
        return QTensor(x, None, None, tuple(x.shape), 16, group)
    D = x.shape[-1]
    g = group if D % group == 0 else D
    xs = x.float().reshape(*x.shape[:-1], D // g, g)
    mn = xs.amin(-1, keepdim=True); mx = xs.amax(-1, keepdim=True)
    levels = (1 << bits) - 1
    scale = ((mx - mn) / levels).clamp_min(1e-8)
    q = torch.round((xs - mn) / scale).clamp(0, levels).to(torch.uint8).reshape(*x.shape[:-1], D)
    if bits == 4:
        q = q.reshape(*x.shape[:-1], D // 2, 2)
        q = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return QTensor(q, scale.squeeze(-1).to(torch.float16), mn.squeeze(-1).to(torch.float16), tuple(x.shape), bits, g)

def dequantize(qt: QTensor, dtype=torch.bfloat16) -> torch.Tensor:
    if qt.bits == 16:
        return qt.data
    D = qt.shape[-1]
    q = qt.data
    if qt.bits == 4:
        lo = q & 0x0F; hi = (q >> 4) & 0x0F
        q = torch.stack([lo, hi], dim=-1).reshape(*qt.shape[:-1], D)
    g = qt.group
    qf = q.float().reshape(*qt.shape[:-1], D // g, g)
    x = qf * qt.scale.float().unsqueeze(-1) + qt.zero.float().unsqueeze(-1)
    return x.reshape(qt.shape).to(dtype)
