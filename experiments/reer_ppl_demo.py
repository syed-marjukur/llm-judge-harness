"""Companion conceptual demo for REER (arXiv:2509.06160).

Illustrates REER's backward search objective:
    z* = argmin_{z in Z} PPL(y | x, z)

Modes:
  - --offline (default): deterministic smoothed bigram/unigram toy LM scoring
    candidate reasoning traces z conditioned on a fixed reference output y.
  - --base-url / --model: optional OpenAI-compatible completions call with logprobs.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass

import httpx
from rich.console import Console
from rich.table import Table

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class CandidateTrace:
    trace_id: str
    kind: str
    reasoning: str


DEFAULT_PROMPT = (
    "Explain why TCP guarantees reliable ordered delivery while UDP does not, "
    "and name one ideal use case for each."
)
DEFAULT_REFERENCE_Y = (
    "TCP is connection-oriented and uses a three-way handshake, sequence numbers, "
    "acknowledgments, and retransmissions to guarantee reliable ordered delivery, "
    "making it ideal for web pages and file transfers. UDP is connectionless without "
    "ordering or retransmission overhead, making it ideal for real-time voice or gaming."
)
DEFAULT_CANDIDATES = [
    CandidateTrace(
        trace_id="z_coherent",
        kind="coherent",
        reasoning=(
            "Define TCP connection-oriented handshake, sequence numbers, acknowledgments, "
            "and retransmissions for reliable ordered delivery; pair with web pages and "
            "file transfers. Contrast UDP connectionless minimal overhead for real-time "
            "voice and gaming."
        ),
    ),
    CandidateTrace(
        trace_id="z_spurious",
        kind="spurious",
        reasoning=(
            "Discuss browser CSS styling, database indexing trees, monitor refresh rates, "
            "and battery chemistry without mentioning network sockets or packet ordering."
        ),
    ),
    CandidateTrace(
        trace_id="z_verbose_diluted",
        kind="verbose",
        reasoning=(
            "First let us warmly appreciate this wonderful question about modern computing "
            "systems and everyday internet experiences. Generally speaking there are many "
            "interesting protocols that operate behind the scenes across networks today. "
            "Briefly mention TCP ordered delivery and UDP overhead, while spending most "
            "sentences repeating general polite introductions and broad commentary."
        ),
    ),
]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def offline_conditional_ppl(prompt: str, reasoning: str, reference_y: str) -> tuple[float, float]:
    """Deterministic toy conditional perplexity PPL(y | x, z) via smoothed unigram+overlap LM.

    Not a neural language model—strictly an offline illustration of how REER ranks
    candidate reasoning traces z by how cleanly they explain a known-good output y.
    """
    ctx_tokens = _tokenize(prompt) + _tokenize(reasoning)
    y_tokens = _tokenize(reference_y)
    if not y_tokens:
        return (1.0, 0.0)

    # Prior smoothing + context token mass (longer unfocused z dilutes probability mass).
    ctx_counts = Counter(ctx_tokens)
    vocab_size = max(50, len(set(ctx_tokens) | set(y_tokens)))
    alpha = 0.35
    denom = len(ctx_tokens) + alpha * vocab_size

    nll_sum = 0.0
    for tok in y_tokens:
        prob = (ctx_counts[tok] + alpha) / denom
        nll_sum -= math.log(prob)

    mean_nll = nll_sum / len(y_tokens)
    ppl = math.exp(mean_nll)
    return (round(ppl, 3), round(mean_nll, 4))


def openai_compat_conditional_ppl(
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    reasoning: str,
    reference_y: str,
) -> tuple[float, float]:
    """Compute exact teacher-forced PPL(y | x, z) via /v1/completions logprobs (echo=True)."""
    prefix = f"Prompt: {prompt}\nReasoning: {reasoning}\nAnswer: "
    full_text = prefix + reference_y
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "prompt": full_text,
        "max_tokens": 0,
        "temperature": 0.0,
        "logprobs": 1,
        "echo": True,
    }
    resp = httpx.post(
        f"{base_url.rstrip('/')}/completions",
        json=payload,
        headers=headers,
        timeout=60.0,
    )
    resp.raise_for_status()
    lp = resp.json()["choices"][0]["logprobs"]
    offsets: list[int] = lp["text_offset"]
    token_logprobs: list[float | None] = lp["token_logprobs"]
    prefix_len = len(prefix)

    y_lps = [
        float(val)
        for off, val in zip(offsets, token_logprobs, strict=False)
        if off >= prefix_len and val is not None
    ]
    if not y_lps:
        raise RuntimeError("No target logprobs returned for reference output y.")
    mean_nll = -sum(y_lps) / len(y_lps)
    return (round(math.exp(mean_nll), 3), round(mean_nll, 4))


def main() -> None:
    parser = argparse.ArgumentParser(description="REER backward-search PPL(y | x, z) demo.")
    parser.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="Use deterministic offline toy conditional LM (default).",
    )
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible /v1 URL.")
    parser.add_argument("--model", type=str, default=None, help="Model ID for live logprobs mode.")
    parser.add_argument("--api-key", type=str, default="EMPTY", help="API key for live endpoint.")
    args = parser.parse_args()

    use_live = args.base_url is not None and args.model is not None
    console = Console()
    mode_label = f"LIVE ({args.model} @ {args.base_url})" if use_live else "OFFLINE toy smoothed LM"

    rows: list[tuple[CandidateTrace, float, float]] = []
    for cand in DEFAULT_CANDIDATES:
        if use_live:
            ppl, nll = openai_compat_conditional_ppl(
                args.base_url,
                args.model,
                args.api_key,
                DEFAULT_PROMPT,
                cand.reasoning,
                DEFAULT_REFERENCE_Y,
            )
        else:
            ppl, nll = offline_conditional_ppl(DEFAULT_PROMPT, cand.reasoning, DEFAULT_REFERENCE_Y)
        rows.append((cand, ppl, nll))

    rows.sort(key=lambda r: r[1])
    best_id = rows[0][0].trace_id

    table = Table(title=f"REER Backward Search Demo — z* = argmin PPL(y | x, z) [{mode_label}]")
    table.add_column("Trace ID")
    table.add_column("Type")
    table.add_column("Tokens(z)", justify="right")
    table.add_column("Mean NLL", justify="right")
    table.add_column("PPL(y | x, z)", justify="right")
    table.add_column("Selected")

    for cand, ppl, nll in rows:
        is_best = cand.trace_id == best_id
        table.add_row(
            cand.trace_id,
            cand.kind,
            str(len(_tokenize(cand.reasoning))),
            f"{nll:.4f}",
            f"{ppl:.3f}",
            "[green]z* (best)[/green]" if is_best else "",
        )
    console.print(table)
    if not use_live:
        console.print(
            "[dim]Offline mode uses a deterministic toy smoothed LM (not empirical LLM logprobs). "
            "Pass --base-url and --model to query an endpoint supporting echo logprobs.[/dim]"
        )


if __name__ == "__main__":
    main()
