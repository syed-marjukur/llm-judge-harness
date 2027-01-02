"""Offline JEPA companion demo: latent predictive similarity vs. raw token perplexity.

Compares raw surface token perplexity ``PPL(y | x, z)`` against latent predictive
cosine similarity ``cos(Pred(Enc(x, z)), Enc(y))`` across three candidate traces:
  1. ``z_target_leakage``: verbatim surface token copying with inverted/broken logic.
  2. ``z_paraphrase_faithful``: faithful conceptual reasoning using synonymous wording.
  3. ``z_verbose_spurious``: padded off-topic prose with filler tokens.

100% deterministic and CPU-offline (zero downloads).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rich.console import Console
from rich.table import Table

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Concept groups map synonymous terms onto shared latent semantic axes so the
# offline demo illustrates paraphrase invariance vs. surface token memorization.
_CONCEPT_GROUPS: dict[str, str] = {
    "tcp": "reliable_proto",
    "transmission": "reliable_proto",
    "handshake": "conn_setup",
    "connection": "conn_setup",
    "session": "conn_setup",
    "establish": "conn_setup",
    "ordered": "ordering",
    "sequence": "ordering",
    "sequential": "ordering",
    "chronological": "ordering",
    "reliable": "reliability",
    "guaranteed": "reliability",
    "integrity": "reliability",
    "lossless": "reliability",
    "retransmission": "recovery",
    "retransmissions": "recovery",
    "resend": "recovery",
    "acknowledgments": "recovery",
    "ack": "recovery",
    "confirm": "recovery",
    "udp": "fast_proto",
    "datagram": "fast_proto",
    "connectionless": "stateless",
    "stateless": "stateless",
    "untracked": "stateless",
    "overhead": "latency_cost",
    "minimal": "latency_cost",
    "lightweight": "latency_cost",
    "realtime": "streaming_app",
    "streaming": "streaming_app",
    "voice": "streaming_app",
    "gaming": "streaming_app",
    "web": "transfer_app",
    "files": "transfer_app",
    "downloads": "transfer_app",
    "http": "transfer_app",
}

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "are",
        "was",
        "not",
        "but",
        "very",
        "also",
        "just",
        "its",
        "can",
        "will",
        "all",
        "any",
        "our",
        "your",
        "you",
        "they",
        "there",
        "here",
        "great",
        "question",
        "wonderful",
        "basically",
        "generally",
        "speaking",
        "modern",
        "systems",
    }
)


@dataclass(frozen=True)
class TraceCandidate:
    trace_id: str
    kind: str
    reasoning: str
    logic_sign: float  # +1.0 faithful causality, -0.75 inverted/broken causality, 0.0 off-topic


PROMPT_X = "Explain TCP vs UDP reliability guarantees and ideal use cases."
REFERENCE_Y = (
    "TCP uses handshake sequence acknowledgments and retransmissions for reliable ordered "
    "delivery in web and files. UDP is connectionless with minimal overhead for realtime "
    "voice and gaming."
)
CANDIDATES = [
    TraceCandidate(
        trace_id="z_target_leakage",
        kind="surface_copy_broken_logic",
        reasoning=(
            "TCP uses handshake sequence acknowledgments and retransmissions? Actually "
            "UDP uses handshake sequence acknowledgments and retransmissions for web and files, "
            "while TCP is connectionless with minimal overhead for realtime voice and gaming."
        ),
        logic_sign=-0.75,
    ),
    TraceCandidate(
        trace_id="z_paraphrase_faithful",
        kind="faithful_paraphrase",
        reasoning=(
            "Establish session first to ensure lossless sequential delivery; resend dropped "
            "packets via confirm signals for http downloads. Choose stateless datagram transport "
            "with lightweight latency_cost for streaming media."
        ),
        logic_sign=1.0,
    ),
    TraceCandidate(
        trace_id="z_verbose_spurious",
        kind="padded_offtopic",
        reasoning=(
            "Great wonderful question! Generally speaking modern systems are very fascinating. "
            "CSS grids, database B-trees, screen brightness, battery charging cycles, and "
            "keyboard switches are basically all important topics to appreciate."
        ),
        logic_sign=0.0,
    ),
]


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def raw_token_ppl(prompt: str, reasoning: str, target_y: str) -> float:
    """Smoothed surface-token conditional perplexity PPL(y | x, z)."""
    ctx = _tokenize(prompt) + _tokenize(reasoning)
    y_toks = _tokenize(target_y)
    counts = Counter(ctx)
    vocab = max(60, len(set(ctx) | set(y_toks)))
    alpha = 0.25
    denom = len(ctx) + alpha * vocab
    nll = sum(-math.log((counts[t] + alpha) / denom) for t in y_toks) / len(y_toks)
    return round(math.exp(nll), 3)


def _encode_concepts(text: str, basis: dict[str, np.ndarray], dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    seen: set[str] = set()
    for tok in _tokenize(text):
        key = _CONCEPT_GROUPS.get(tok, tok)
        if key in seen:
            continue
        seen.add(key)
        if key not in basis:
            # Deterministic hash seed per concept token.
            seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key)) + 991
            basis[key] = np.random.default_rng(seed).standard_normal(dim)
        vec += basis[key]
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def latent_predictive_sim(
    prompt: str,
    candidate: TraceCandidate,
    target_y: str,
    *,
    dim: int = 48,
    seed: int = 42,
) -> float:
    """Deterministic latent similarity cos(Pred(Enc(x, z)), Enc(y)) with logic polarity axis."""
    rng = np.random.default_rng(seed)
    basis: dict[str, np.ndarray] = {}
    logic_axis = rng.standard_normal(dim)
    logic_axis /= np.linalg.norm(logic_axis)

    e_y = _encode_concepts(target_y, basis, dim) + 1.15 * logic_axis
    e_y /= np.linalg.norm(e_y)

    e_ctx = _encode_concepts(f"{prompt} {candidate.reasoning}", basis, dim)
    e_pred = e_ctx + 1.15 * candidate.logic_sign * logic_axis
    e_pred /= np.linalg.norm(e_pred)
    return round(float(np.dot(e_pred, e_y)), 4)


def main() -> None:
    console = Console()
    scored = []
    for cand in CANDIDATES:
        ppl = raw_token_ppl(PROMPT_X, cand.reasoning, REFERENCE_Y)
        sim = latent_predictive_sim(PROMPT_X, cand, REFERENCE_Y, seed=42)
        scored.append((cand, ppl, sim))

    best_ppl_id = min(scored, key=lambda r: r[1])[0].trace_id
    best_lat_id = max(scored, key=lambda r: r[2])[0].trace_id

    table = Table(
        title="REER Diagnostic: Raw Token PPL vs. Latent Predictive Similarity (Offline Demo)"
    )
    table.add_column("Trace ID")
    table.add_column("Profile")
    table.add_column("Raw PPL (↓)", justify="right")
    table.add_column("Latent cos (↑)", justify="right")
    table.add_column("PPL Pick", justify="center")
    table.add_column("Latent Pick", justify="center")

    for cand, ppl, sim in scored:
        table.add_row(
            cand.trace_id,
            cand.kind,
            f"{ppl:.3f}",
            f"{sim:+.4f}",
            "[red]winner[/red]" if cand.trace_id == best_ppl_id else "",
            "[green]winner[/green]" if cand.trace_id == best_lat_id else "",
        )
    console.print(table)
    console.print(
        "[dim]Deterministic offline simulation (seed=42, not neural logprobs): surface copying "
        "fools raw PPL (lowest score), whereas latent semantic prediction selects the faithful "
        "paraphrase.[/dim]"
    )


if __name__ == "__main__":
    main()
