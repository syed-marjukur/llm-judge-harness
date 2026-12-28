"""Deterministic model-agnostic token counting helper."""

from __future__ import annotations

import functools
import re

try:
    import tiktoken
except ImportError:  # pragma: no cover - tiktoken is a required dependency
    tiktoken = None  # type: ignore[assignment]

_FALLBACK_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@functools.lru_cache(maxsize=4)
def _get_encoding(encoding_name: str = "cl100k_base"):
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        # Offline fallback if tiktoken BPE cache isn't pre-populated
        return None


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return a deterministic token count using tiktoken cl100k_base (with regex fallback)."""
    if not text:
        return 0
    enc = _get_encoding(encoding_name)
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return len(_FALLBACK_WORD_RE.findall(text))
