"""CPU unit tests for training/llm_jepa_loss.py (NumPy core + optional PyTorch tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from training.llm_jepa_loss import (
    LLMJepaLossConfig,
    NumpyToyTransformer,
    build_judge_jepa_views,
    build_packed_two_view_mask_np,
    compute_llm_jepa_loss_numpy,
    get_view_extraction_indices,
    sample_jepa_dropout_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("k", [0, 1, 2])
def test_packed_two_view_mask_isolation_and_indices(k: int) -> None:
    len_v1, len_v2 = 5, 4
    b1 = len_v1 + k
    mask = build_packed_two_view_mask_np(len_v1, len_v2, num_pred_tokens=k)
    assert mask.shape == (b1 + len_v2, b1 + len_v2)

    # All cross-view attention entries must be strictly -inf.
    assert np.all(np.isneginf(mask[:b1, b1:]))
    assert np.all(np.isneginf(mask[b1:, :b1]))

    # Within each block, lower triangle is 0.0 and strict upper triangle is -inf.
    for i in range(b1):
        for j in range(b1):
            assert (mask[i, j] == 0.0) if j <= i else np.isneginf(mask[i, j])
    for i in range(len_v2):
        for j in range(len_v2):
            assert (mask[b1 + i, b1 + j] == 0.0) if j <= i else np.isneginf(mask[b1 + i, b1 + j])

    pred_idx, target_idx = get_view_extraction_indices(len_v1, len_v2, num_pred_tokens=k)
    if k == 0:
        assert pred_idx == [len_v1 - 1]
    else:
        assert pred_idx == list(range(len_v1, len_v1 + k))
    assert target_idx == b1 + len_v2 - 1


@pytest.mark.parametrize("k", [0, 1, 2])
def test_toy_transformer_no_cross_view_leakage(k: int) -> None:
    model = NumpyToyTransformer(vocab_size=32, d_model=16, seed=7)
    cfg = LLMJepaLossConfig(gamma=1.0, lmbda=0.5, num_pred_tokens=k, jepa_dropout=0.0)
    v1_a = np.array([1, 2, 3, 4], dtype=np.int64)
    v2_a = np.array([10, 11, 12], dtype=np.int64)
    v1_b = np.array([5, 6, 7, 8], dtype=np.int64)
    v2_b = np.array([15, 16, 17], dtype=np.int64)
    pred_id = 31

    out_aa = model.pack_and_loss(v1_a, v2_a, pred_id, cfg)
    out_ab = model.pack_and_loss(v1_a, v2_b, pred_id, cfg)
    out_ba = model.pack_and_loss(v1_b, v2_a, pred_id, cfg)

    b1 = len(v1_a) + k
    # Changing v2 must leave Block 1 hidden states bit-identical.
    assert np.allclose(out_aa["hidden"][:b1], out_ab["hidden"][:b1], atol=0.0)
    # Changing v1 must leave Block 2 hidden states bit-identical.
    assert np.allclose(out_aa["hidden"][b1:], out_ba["hidden"][b1:], atol=0.0)


def test_gamma_must_be_strictly_positive() -> None:
    with pytest.raises(ValidationError, match="gamma must be strictly > 0"):
        LLMJepaLossConfig(gamma=0.0, lmbda=0.5)
    with pytest.raises(ValidationError, match="gamma must be strictly > 0"):
        LLMJepaLossConfig(gamma=-1.0, lmbda=0.5)


def test_jepa_dropout_mask_behavior() -> None:
    m1 = sample_jepa_dropout_mask(2000, drop_prob=0.6, seed=123)
    m2 = sample_jepa_dropout_mask(2000, drop_prob=0.6, seed=123)
    assert np.array_equal(m1, m2)
    assert set(np.unique(m1)).issubset({0.0, 1.0})
    # Kept fraction should be close to 1 - 0.6 = 0.4.
    assert 0.35 <= float(np.mean(m1)) <= 0.45

    cfg = LLMJepaLossConfig(gamma=1.0, lmbda=0.5, jepa_dropout=0.5)
    ntp = np.array([1.2, 0.8])
    pred = np.array([[1.0, 0.0], [0.0, 1.0]])
    targ = np.array([[0.0, 1.0], [0.0, 1.0]])
    dropped = compute_llm_jepa_loss_numpy(ntp, pred, targ, cfg, active_mask=np.array([0.0, 0.0]))
    assert dropped["jepa_loss"] == 0.0
    assert dropped["active_fraction"] == 0.0
    assert dropped["total_loss"] == pytest.approx(float(np.mean(ntp)))


def test_toy_transformer_finite_difference_loss_gradients() -> None:
    model = NumpyToyTransformer(vocab_size=32, d_model=16, seed=11)
    cfg = LLMJepaLossConfig(gamma=1.0, lmbda=0.7, num_pred_tokens=1, jepa_dropout=0.0)
    v1 = np.array([2, 4, 6, 8], dtype=np.int64)
    v2 = np.array([9, 11, 13, 15], dtype=np.int64)
    pred_id = 31
    eps = 1e-5

    # Active JEPA loss: changing [PRED] embedding must produce non-zero JEPA gradient.
    base_val = model.embed[pred_id, 0]
    model.embed[pred_id, 0] = base_val + eps
    l_plus = model.pack_and_loss(v1, v2, pred_id, cfg, active_mask=np.array([1.0]))
    model.embed[pred_id, 0] = base_val - eps
    l_minus = model.pack_and_loss(v1, v2, pred_id, cfg, active_mask=np.array([1.0]))
    model.embed[pred_id, 0] = base_val
    jepa_grad_active = (l_plus["jepa_loss"] - l_minus["jepa_loss"]) / (2.0 * eps)
    assert np.isfinite(jepa_grad_active)
    assert abs(jepa_grad_active) > 1e-5

    # Dropped JEPA loss: JEPA contribution and its gradient are strictly 0.0,
    # while NTP gradient remains active via the tied LM output head.
    model.embed[pred_id, 0] = base_val + eps
    ld_plus = model.pack_and_loss(v1, v2, pred_id, cfg, active_mask=np.array([0.0]))
    model.embed[pred_id, 0] = base_val - eps
    ld_minus = model.pack_and_loss(v1, v2, pred_id, cfg, active_mask=np.array([0.0]))
    model.embed[pred_id, 0] = base_val
    jepa_grad_dropped = (ld_plus["jepa_loss"] - ld_minus["jepa_loss"]) / (2.0 * eps)
    total_grad_dropped = (ld_plus["total_loss"] - ld_minus["total_loss"]) / (2.0 * eps)
    ntp_grad_dropped = (ld_plus["ntp_loss"] - ld_minus["ntp_loss"]) / (2.0 * eps)
    assert jepa_grad_dropped == pytest.approx(0.0, abs=1e-12)
    assert total_grad_dropped == pytest.approx(cfg.gamma * ntp_grad_dropped, abs=1e-12)
    assert abs(ntp_grad_dropped) > 1e-5
    assert ld_plus["ntp_loss"] > 0.0


def test_build_judge_jepa_views_from_repo_data() -> None:
    views = build_judge_jepa_views(REPO_ROOT / "data")
    verb_views = [v for v in views if v.view_type == "verbosity_invariance"]
    align_views = [v for v in views if v.view_type == "judgment_alignment"]
    assert len(verb_views) == 28
    assert len(align_views) == 28 + 56


def test_torch_llm_jepa_autograd_optional() -> None:
    torch = pytest.importorskip("torch")
    from training.llm_jepa_loss import (
        build_packed_two_view_mask,
        build_torch_llm_jepa_loss,
        build_torch_toy_transformer,
    )

    cfg = LLMJepaLossConfig(gamma=1.0, lmbda=0.5, num_pred_tokens=1, jepa_dropout=0.0)
    model = build_torch_toy_transformer(vocab_size=32, d_model=16)
    loss_fn = build_torch_llm_jepa_loss(cfg)

    v1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    pred = torch.tensor([[31]], dtype=torch.long)
    v2 = torch.tensor([[10, 11, 12]], dtype=torch.long)
    packed = torch.cat([v1, pred, v2], dim=1)
    mask = build_packed_two_view_mask(4, 3, num_pred_tokens=1)

    hidden, logits = model(packed, mask)
    pred_h = hidden[:, 4, :]
    targ_h = hidden[:, -1, :]
    ntp = torch.nn.functional.cross_entropy(
        logits[:, 5:-1, :].reshape(-1, 32), v2[:, 1:].reshape(-1)
    )
    total, jepa, _ = loss_fn(ntp, pred_h, targ_h)
    total.backward()
    assert model.embed.weight.grad is not None
    assert float(model.embed.weight.grad.abs().sum()) > 0.0
    assert float(jepa.item()) >= 0.0
