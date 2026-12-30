"""Unit, gradient, and integration tests for H-Net Dynamic Chunking (`luminamoon.experimental.nn`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from luminamoon.data import StringTensor
from luminamoon.experimental.nn import (
    DynamicChunker,
    DynamicChunkingRouter,
    hnet_ema_scan,
    hnet_ratio_loss,
    string_tensor_to_byte_batch,
)
from luminamoon.optimizer import LuminaV


def test_hnet_ema_scan_gradcheck_fp64() -> None:
    torch.manual_seed(0)
    z = torch.randn((2, 6, 8), dtype=torch.float64, requires_grad=True)
    p = torch.sigmoid(torch.randn((2, 6), dtype=torch.float64)).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(hnet_ema_scan, (z, p), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_hnet_ema_scan_values_and_dtypes() -> None:
    z = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    p = torch.tensor([[1.0, 0.5, 0.25]])
    out = hnet_ema_scan(z, p)
    # j=0: [1, 2]; j=1: 0.5*[3,4]+0.5*[1,2]=[2,3]; j=2: 0.25*[5,6]+0.75*[2,3]=[2.75,3.75]
    expected = torch.tensor([[[1.0, 2.0], [2.0, 3.0], [2.75, 3.75]]])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    for dt in (torch.bfloat16, torch.float16):
        z_low = z.to(dt).requires_grad_(True)
        p_low = p.to(dt).requires_grad_(True)
        y = hnet_ema_scan(z_low, p_low)
        assert y.dtype == dt
        y.sum().backward()
        assert z_low.grad is not None and torch.isfinite(z_low.grad).all()
        assert p_low.grad is not None and torch.isfinite(p_low.grad).all()


def test_hnet_ratio_loss_minimum_and_validation() -> None:
    n = 4.0
    # Global minimum occurs at F = G = 1/N -> loss = 1.0
    b_opt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    p_opt = torch.full((1, 4), 1.0 / n)
    loss_opt = hnet_ratio_loss(b_opt, p_opt, target_ratio=n)
    assert torch.isclose(loss_opt, torch.tensor(1.0), atol=1e-6)

    # Collapse to all-ones (F=G=1) yields higher loss (N = 4.0)
    b_all = torch.ones((1, 4))
    p_all = torch.ones((1, 4))
    loss_all = hnet_ratio_loss(b_all, p_all, target_ratio=n)
    assert loss_all.item() > loss_opt.item()

    with pytest.raises(ValueError, match="target_ratio"):
        hnet_ratio_loss(b_opt, p_opt, target_ratio=1.0)


def test_dynamic_chunker_string_tensor_end_to_end_and_edge_cases() -> None:
    torch.manual_seed(7)
    st = StringTensor.from_list([
        "luminamoon dynamic chunking from raw UTF-8 bytes",
        "short",
    ])
    byte_ids, valid_mask = string_tensor_to_byte_batch(st, max_len=64)
    assert byte_ids.shape == (2, 64)
    assert valid_mask[0].sum().item() == len("luminamoon dynamic chunking from raw UTF-8 bytes")
    assert valid_mask[1].sum().item() == 5

    emb = nn.Embedding(257, 32, padding_idx=256)
    chunker = DynamicChunker(d_model=32, target_ratio=4.0)
    proj = nn.Linear(32, 32)
    head = nn.Linear(32, 256)
    opt = LuminaV(list(emb.parameters()) + list(chunker.parameters()) + list(proj.parameters()) + list(head.parameters()), lr=2e-3)

    def backbone(z_chunks: torch.Tensor, _pad_mask: torch.Tensor) -> torch.Tensor:
        return F.gelu(proj(z_chunks))

    losses = []
    for _ in range(8):
        opt.zero_grad()
        x = emb(byte_ids[:, :-1])
        out, r_loss, b_hard, p = chunker(x, backbone, valid_mask=valid_mask[:, :-1])
        assert out.shape == x.shape
        assert b_hard[:, 0].eq(1.0).all()
        assert (p >= 0.0).all() and (p <= 1.0).all()
        targets = byte_ids[:, 1:].masked_fill(~valid_mask[:, 1:], -100)
        nll = F.cross_entropy(head(out).reshape(-1, 256), targets.reshape(-1), ignore_index=-100)
        loss = nll + 0.05 * r_loss
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]

    # Edge case: L = 1 single-position sequence & empty validation
    router = DynamicChunkingRouter(32, target_ratio=4.0)
    b1, p1, l1 = router(torch.randn(2, 1, 32))
    assert b1.shape == (2, 1) and b1.eq(1.0).all()
    assert p1.shape == (2, 1) and p1.eq(1.0).all()
    assert torch.isfinite(l1)
    with pytest.raises(ValueError, match="non-empty"):
        router(torch.randn(2, 0, 32))
    # Edge case: all-pad row keeps chunk_pad_mask True
    all_pad_mask = torch.tensor([[True, True, False], [False, False, False]])
    _, pad_state = chunker.chunk(torch.randn(2, 3, 32), valid_mask=all_pad_mask)
    assert pad_state.chunk_pad_mask[1, 0].item() is True
