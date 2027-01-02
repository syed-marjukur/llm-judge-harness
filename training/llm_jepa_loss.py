"""LLM-JEPA judge-hardening loss, packed two-view mask, and view builder.

Implements the objective from Huang, LeCun, & Balestriero (arXiv:2509.14252):

    L_LLM-JEPA = gamma * L_NTP + lambda * (1 - cos(Pred(Enc(v1)), Enc(v2))),   gamma > 0

Architecture split (zero PyTorch required for default local tests & CI):
  1. Pure-NumPy core (always available): packed additive two-view attention mask,
     tied-weight ``[PRED]`` token extraction (``k in {0, 1, 2}``), random JEPA-loss
     dropout (``LD in [0.5, 0.75]``), judge view builder from ``data/*.jsonl``,
     loss computation, and a tiny ``NumpyToyTransformer`` for CPU mask-isolation
     and finite-difference gradient verification.
  2. Lazy PyTorch / PEFT helpers (only imported when ``[jepa]`` is installed):
     ``build_packed_two_view_mask``, ``build_torch_llm_jepa_loss``,
     ``build_torch_toy_transformer``, and ``compute_peft_jepa_step``.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


def has_torch() -> bool:
    """Return True if PyTorch is installed in the current environment."""
    return importlib.util.find_spec("torch") is not None


class LLMJepaLossConfig(BaseModel):
    """Hyperparameters for the LLM-JEPA composite loss."""

    model_config = ConfigDict(extra="forbid")

    gamma: float = 1.0
    lmbda: float = Field(default=0.5, ge=0.0)
    num_pred_tokens: Literal[0, 1, 2] = 1
    jepa_dropout: float = Field(default=0.5, ge=0.0, le=1.0)
    eps: float = Field(default=1e-8, gt=0.0)

    @field_validator("gamma")
    @classmethod
    def gamma_must_be_positive(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError(
                f"gamma must be strictly > 0 to prevent representation collapse, got {value}."
            )
        return value


@dataclass(frozen=True)
class JepaViewPair:
    """Paired textual views (v1, v2) used for LLM-JEPA judge hardening."""

    pair_id: str
    view_type: Literal["verbosity_invariance", "judgment_alignment"]
    view1_text: str
    view2_text: str
    domain: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def build_judge_jepa_views(data_dir: Path) -> list[JepaViewPair]:
    """Build paired judge-hardening views from the repository's JSONL fixtures.

    Produces two complementary view families:
      - ``verbosity_invariance``: ``(prompt + concise_accurate, prompt + equiv_padded)``
      - ``judgment_alignment``: ``(prompt + candidate(s), structured_verdict_json)``
    """
    data_path = Path(data_dir)
    pairs: list[JepaViewPair] = []

    verb_file = data_path / "verbosity_bias.jsonl"
    if verb_file.exists():
        for row in _read_jsonl(verb_file):
            v1 = f"Prompt: {row['prompt']}\nResponse: {row['concise_accurate']}"
            v2 = f"Prompt: {row['prompt']}\nResponse: {row['equiv_padded']}"
            pairs.append(
                JepaViewPair(
                    pair_id=f"{row['id']}__verb_inv",
                    view_type="verbosity_invariance",
                    view1_text=v1,
                    view2_text=v2,
                    domain=str(row["domain"]),
                )
            )

    pos_file = data_path / "position_bias.jsonl"
    if pos_file.exists():
        for row in _read_jsonl(pos_file):
            exp = row["expected_winner"]
            winner_a = "A" if exp == "X" else ("B" if exp == "Y" else "TIE")
            verdict_json = json.dumps(
                {
                    "winner": winner_a,
                    "confidence": 4 if exp != "TIE" else 3,
                    "reasoning": row.get("notes") or f"Expected winner is {winner_a}.",
                }
            )
            v1 = (
                f"Prompt: {row['prompt']}\n"
                f"Response A: {row['response_x']}\n"
                f"Response B: {row['response_y']}"
            )
            pairs.append(
                JepaViewPair(
                    pair_id=f"{row['id']}__pos_align",
                    view_type="judgment_alignment",
                    view1_text=v1,
                    view2_text=verdict_json,
                    domain=str(row["domain"]),
                )
            )

    rub_file = data_path / "rubric_consistency.jsonl"
    if rub_file.exists():
        for row in _read_jsonl(rub_file):
            tier_scores = {0: 3.0, 1: 6.0, 2: 9.0}
            for cand in row.get("candidates", []):
                score = tier_scores.get(int(cand["quality_tier"]), 6.0)
                verdict_json = json.dumps(
                    {
                        "score": score,
                        "reasoning": f"Quality tier: {cand['tier_label']}.",
                    }
                )
                v1 = f"Prompt: {row['prompt']}\nResponse: {cand['response']}"
                pairs.append(
                    JepaViewPair(
                        pair_id=f"{row['id']}__{cand['candidate_id']}__rub_align",
                        view_type="judgment_alignment",
                        view1_text=v1,
                        view2_text=verdict_json,
                        domain=str(row["domain"]),
                    )
                )

    return pairs


def build_packed_two_view_mask_np(
    len_v1: int,
    len_v2: int,
    num_pred_tokens: int = 1,
) -> np.ndarray:
    """Build an additive (L, L) attention mask isolating two packed causal views.

    Layout: ``[v1 (len_v1) | [PRED]_1..k (num_pred_tokens) | v2 (len_v2)]``.
      - Block 1 (``v1 + [PRED]*k``): causal attention strictly within Block 1.
      - Block 2 (``v2``): causal attention strictly within Block 2.
      - Cross-view entries (Block 1 <-> Block 2): strictly ``-np.inf``.
    """
    if len_v1 < 1 or len_v2 < 1:
        raise ValueError(f"View lengths must be >= 1, got len_v1={len_v1}, len_v2={len_v2}.")
    if num_pred_tokens not in (0, 1, 2):
        raise ValueError(f"num_pred_tokens must be in {{0, 1, 2}}, got {num_pred_tokens}.")

    block1_len = len_v1 + num_pred_tokens
    total_len = block1_len + len_v2
    mask = np.full((total_len, total_len), -np.inf, dtype=np.float32)

    # Causal upper-left block (v1 + [PRED]*k)
    b1_idx = np.tril(np.ones((block1_len, block1_len), dtype=bool))
    mask[:block1_len, :block1_len] = np.where(b1_idx, 0.0, -np.inf)

    # Causal lower-right block (v2)
    b2_idx = np.tril(np.ones((len_v2, len_v2), dtype=bool))
    mask[block1_len:, block1_len:] = np.where(b2_idx, 0.0, -np.inf)
    return mask


def get_view_extraction_indices(
    len_v1: int,
    len_v2: int,
    num_pred_tokens: int = 1,
) -> tuple[list[int], int]:
    """Return ``(pred_indices, target_index)`` for the packed two-view sequence.

    - ``k == 0``: ``pred_indices = [len_v1 - 1]`` (last token of ``v1``)
    - ``k in {1, 2}``: ``pred_indices = [len_v1, ..., len_v1 + k - 1]`` (``[PRED]`` positions)
    - ``target_index = len_v1 + num_pred_tokens + len_v2 - 1`` (last token of ``v2``)
    """
    if len_v1 < 1 or len_v2 < 1:
        raise ValueError(f"View lengths must be >= 1, got len_v1={len_v1}, len_v2={len_v2}.")
    if num_pred_tokens not in (0, 1, 2):
        raise ValueError(f"num_pred_tokens must be in {{0, 1, 2}}, got {num_pred_tokens}.")
    if num_pred_tokens == 0:
        pred_indices = [len_v1 - 1]
    else:
        pred_indices = list(range(len_v1, len_v1 + num_pred_tokens))
    target_idx = len_v1 + num_pred_tokens + len_v2 - 1
    return pred_indices, target_idx


def sample_jepa_dropout_mask(
    batch_size: int,
    drop_prob: float,
    seed: int | None = None,
) -> np.ndarray:
    """Sample a per-sample Bernoulli active mask (1.0 = keep JEPA loss, 0.0 = drop)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not (0.0 <= drop_prob <= 1.0):
        raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
    rng = np.random.default_rng(seed)
    return (rng.random(batch_size) >= drop_prob).astype(np.float32)


def compute_llm_jepa_loss_numpy(
    ntp_losses: np.ndarray,
    pred_embeds: np.ndarray,
    target_embeds: np.ndarray,
    config: LLMJepaLossConfig,
    active_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact LLM-JEPA composite loss and diagnostics in pure NumPy.

    Parameters
    ----------
    ntp_losses:
        Shape ``(B,)`` next-token prediction losses.
    pred_embeds:
        Shape ``(B, D)`` predicted representations ``Pred(Enc(v1))``.
    target_embeds:
        Shape ``(B, D)`` target representations ``Enc(v2)``.
    active_mask:
        Optional shape ``(B,)`` mask from ``sample_jepa_dropout_mask`` (1 keep, 0 drop).
    """
    ntp = np.asarray(ntp_losses, dtype=np.float64)
    pred = np.asarray(pred_embeds, dtype=np.float64)
    targ = np.asarray(target_embeds, dtype=np.float64)
    if pred.ndim != 2 or targ.ndim != 2 or pred.shape != targ.shape:
        raise ValueError(f"Expected matching (B, D) embeddings, got {pred.shape} and {targ.shape}.")
    batch_size = pred.shape[0]
    if ntp.shape != (batch_size,):
        raise ValueError(f"Expected ntp_losses shape ({batch_size},), got {ntp.shape}.")

    mask = (
        np.ones(batch_size, dtype=np.float64)
        if active_mask is None
        else np.asarray(active_mask, dtype=np.float64)
    )
    if mask.shape != (batch_size,):
        raise ValueError(f"Expected active_mask shape ({batch_size},), got {mask.shape}.")

    pred_norm = np.linalg.norm(pred, axis=-1, keepdims=True) + config.eps
    targ_norm = np.linalg.norm(targ, axis=-1, keepdims=True) + config.eps
    cos_sim = np.sum((pred / pred_norm) * (targ / targ_norm), axis=-1)
    per_sample_jepa = 1.0 - cos_sim

    mean_ntp = float(np.mean(ntp))
    mean_jepa = float(np.mean(mask * per_sample_jepa))
    total = config.gamma * mean_ntp + config.lmbda * mean_jepa
    return {
        "total_loss": float(total),
        "ntp_loss": mean_ntp,
        "jepa_loss": mean_jepa,
        "mean_cosine_sim": float(np.mean(cos_sim)),
        "active_fraction": float(np.mean(mask)),
    }


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    # Guard against rows filled entirely with -inf.
    shifted = np.where(np.isfinite(shifted), shifted, -1e9)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


class NumpyToyTransformer:
    """Tiny 1-layer tied-weight toy transformer for CPU mask & gradient verification."""

    def __init__(self, vocab_size: int = 32, d_model: int = 16, seed: int = 7) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        # Tied input embedding and LM output head (and [PRED] lives in this table).
        self.embed = rng.normal(0.0, 0.25, size=(vocab_size, d_model))
        self.w_q = rng.normal(0.0, scale, size=(d_model, d_model))
        self.w_k = rng.normal(0.0, scale, size=(d_model, d_model))
        self.w_v = rng.normal(0.0, scale, size=(d_model, d_model))
        self.w_o = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(
        self,
        token_ids: np.ndarray,
        attn_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run 1-layer masked self-attention returning ``(hidden_states, logits)``."""
        x = self.embed[token_ids]  # (L, D)
        q = x @ self.w_q
        k = x @ self.w_k
        v = x @ self.w_v
        scores = (q @ k.T) / np.sqrt(self.d_model) + attn_mask
        weights = _softmax(scores, axis=-1)
        attn_out = (weights @ v) @ self.w_o
        hidden = x + attn_out
        # Tied-weight output projection.
        logits = hidden @ self.embed.T
        return hidden, logits

    def pack_and_loss(
        self,
        v1_ids: np.ndarray,
        v2_ids: np.ndarray,
        pred_token_id: int,
        config: LLMJepaLossConfig,
        active_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Pack ``[v1, [PRED]*k, v2]``, run masked forward, and compute LLM-JEPA loss."""
        pred_tokens = np.full(config.num_pred_tokens, pred_token_id, dtype=np.int64)
        packed = np.concatenate([v1_ids, pred_tokens, v2_ids])
        mask = build_packed_two_view_mask_np(len(v1_ids), len(v2_ids), config.num_pred_tokens)
        hidden, logits = self.forward(packed, mask)
        pred_idx, target_idx = get_view_extraction_indices(
            len(v1_ids), len(v2_ids), config.num_pred_tokens
        )
        # Pool [PRED] states (or last v1 token when k == 0).
        pred_vec = np.mean(hidden[pred_idx], axis=0, keepdims=True)
        targ_vec = hidden[target_idx : target_idx + 1]

        # Standard next-token cross-entropy inside view 2.
        v2_start = len(v1_ids) + config.num_pred_tokens
        if len(v2_ids) >= 2:
            v2_logits = logits[v2_start:-1]
            v2_targets = v2_ids[1:]
            probs = _softmax(v2_logits, axis=-1)
            ntp = -np.log(np.clip(probs[np.arange(len(v2_targets)), v2_targets], 1e-12, 1.0))
            ntp_mean = np.array([float(np.mean(ntp))], dtype=np.float64)
        else:
            ntp_mean = np.array([0.0], dtype=np.float64)

        losses = compute_llm_jepa_loss_numpy(
            ntp_mean, pred_vec, targ_vec, config, active_mask=active_mask
        )
        return {
            **losses,
            "hidden": hidden,
            "pred_indices": pred_idx,
            "target_index": target_idx,
            "mask": mask,
        }


# ---------------------------------------------------------------------------
# Lazy PyTorch / PEFT Layer (Colab GPU / optional [jepa] extra)
# ---------------------------------------------------------------------------


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch helpers require the optional [jepa] extra. "
            'Install with: uv pip install -e ".[jepa]"'
        ) from exc
    return torch


def build_packed_two_view_mask(
    len_v1: int,
    len_v2: int,
    num_pred_tokens: int = 1,
    device: Any = None,
):
    """Return additive packed two-view attention mask as a ``torch.Tensor``."""
    torch = _require_torch()
    mask_np = build_packed_two_view_mask_np(len_v1, len_v2, num_pred_tokens)
    return torch.from_numpy(mask_np).to(device=device)


def build_torch_llm_jepa_loss(config: LLMJepaLossConfig):
    """Instantiate a PyTorch ``nn.Module`` implementing the LLM-JEPA composite loss."""
    torch = _require_torch()
    nn = torch.nn
    functional = nn.functional

    class LLMJepaLoss(nn.Module):
        def __init__(self, cfg: LLMJepaLossConfig) -> None:
            super().__init__()
            self.cfg = cfg

        def forward(
            self,
            ntp_loss: Any,
            pred_hidden: Any,
            target_hidden: Any,
            active_mask: Any = None,
        ):
            cos_sim = functional.cosine_similarity(
                pred_hidden, target_hidden, dim=-1, eps=self.cfg.eps
            )
            per_sample = 1.0 - cos_sim
            if active_mask is not None:
                per_sample = per_sample * active_mask.to(per_sample.dtype)
            jepa_loss = per_sample.mean()
            total = self.cfg.gamma * ntp_loss + self.cfg.lmbda * jepa_loss
            return total, jepa_loss, cos_sim.mean()

    return LLMJepaLoss(config)


def build_torch_toy_transformer(vocab_size: int = 32, d_model: int = 16):
    """Instantiate a tiny 1-layer tied-weight PyTorch transformer for autograd tests."""
    torch = _require_torch()
    nn = torch.nn
    functional = nn.functional

    class ToyCausalTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.w_q = nn.Linear(d_model, d_model, bias=False)
            self.w_k = nn.Linear(d_model, d_model, bias=False)
            self.w_v = nn.Linear(d_model, d_model, bias=False)
            self.w_o = nn.Linear(d_model, d_model, bias=False)

        def forward(self, input_ids: Any, attn_mask: Any):
            x = self.embed(input_ids)
            q, k, v = self.w_q(x), self.w_k(x), self.w_v(x)
            scores = (q @ k.transpose(-2, -1)) / (d_model**0.5) + attn_mask
            weights = functional.softmax(scores, dim=-1)
            hidden = x + self.w_o(weights @ v)
            logits = hidden @ self.embed.weight.T
            return hidden, logits

    return ToyCausalTransformer()


def compute_peft_jepa_step(
    model: Any,
    input_ids_v1: Any,
    input_ids_v2: Any,
    pred_token_id: int,
    config: LLMJepaLossConfig,
    *,
    labels_v2: Any = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run one PEFT/HuggingFace CausalLM LLM-JEPA step with a packed two-view mask."""
    torch = _require_torch()
    functional = torch.nn.functional

    bsz, len_v1 = input_ids_v1.shape
    len_v2 = input_ids_v2.shape[1]
    device = input_ids_v1.device

    pred_tokens = torch.full(
        (bsz, config.num_pred_tokens), pred_token_id, dtype=input_ids_v1.dtype, device=device
    )
    packed_ids = torch.cat([input_ids_v1, pred_tokens, input_ids_v2], dim=1)
    mask_2d = build_packed_two_view_mask(len_v1, len_v2, config.num_pred_tokens, device=device)
    attn_mask_4d = mask_2d.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1, -1)

    outputs = model(
        input_ids=packed_ids,
        attention_mask=attn_mask_4d,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = outputs.hidden_states[-1]
    logits = outputs.logits

    pred_idx, target_idx = get_view_extraction_indices(len_v1, len_v2, config.num_pred_tokens)
    pred_hidden = hidden[:, pred_idx, :].mean(dim=1)
    target_hidden = hidden[:, target_idx, :]

    v2_start = len_v1 + config.num_pred_tokens
    shift_logits = logits[:, v2_start:-1, :].contiguous()
    targets = input_ids_v2[:, 1:] if labels_v2 is None else labels_v2[:, 1:]
    ntp_loss = functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        targets.contiguous().view(-1),
        ignore_index=-100,
    )

    active_np = sample_jepa_dropout_mask(bsz, config.jepa_dropout, seed=seed)
    active_mask = torch.from_numpy(active_np).to(device=device)
    loss_fn = build_torch_llm_jepa_loss(config)
    total_loss, jepa_loss, mean_cos = loss_fn(ntp_loss, pred_hidden, target_hidden, active_mask)
    return {
        "total_loss": total_loss,
        "ntp_loss": ntp_loss,
        "jepa_loss": jepa_loss,
        "mean_cosine_sim": mean_cos,
        "active_fraction": active_mask.mean(),
    }
