"""Optional LLM-JEPA judge-hardening training modules (Colab GPU / [jepa] extra)."""

from training.llm_jepa_loss import (
    JepaViewPair,
    LLMJepaLossConfig,
    NumpyToyTransformer,
    build_judge_jepa_views,
    build_packed_two_view_mask_np,
    compute_llm_jepa_loss_numpy,
    get_view_extraction_indices,
    has_torch,
    sample_jepa_dropout_mask,
)

__all__ = [
    "JepaViewPair",
    "LLMJepaLossConfig",
    "NumpyToyTransformer",
    "build_judge_jepa_views",
    "build_packed_two_view_mask_np",
    "compute_llm_jepa_loss_numpy",
    "get_view_extraction_indices",
    "has_torch",
    "sample_jepa_dropout_mask",
]
