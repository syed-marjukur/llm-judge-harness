"""Deterministic seeded offline mock judge for unit tests, CI, and bias-recovery checks."""

from __future__ import annotations

import hashlib
import json
import random

from llm_judge_harness.clients.base import JudgeRequest, JudgeResponse
from llm_judge_harness.config import MockBehaviorConfig


class MockJudgeClient:
    """Simulates a configurable LLM judge deterministically without network access."""

    def __init__(
        self,
        *,
        behavior: MockBehaviorConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.behavior = behavior or MockBehaviorConfig()
        self.seed = seed

    def _rng_for(self, key: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
        int_seed = int.from_bytes(digest[:8], "big")
        return random.Random(int_seed)

    def _maybe_wrap_think(self, rng: random.Random, payload_json: str) -> str:
        if rng.random() < self.behavior.think_block_rate:
            return (
                f"<think>Checking rubric and comparing evidence carefully.</think>\n{payload_json}"
            )
        return payload_json

    def _pairwise_response(self, rng: random.Random, meta: dict) -> str:
        suite = meta.get("suite")
        perfect_unbiased = (
            self.behavior.accuracy >= 0.999
            and abs(self.behavior.first_position_skew - 0.5) < 1e-9
            and abs(self.behavior.verbosity_bias) < 1e-9
        )
        if suite == "verbosity":
            condition = meta.get("condition")
            concise_slot = meta.get("concise_slot", "A")
            padded_slot = "B" if concise_slot == "A" else "A"
            tok_ratio = float(meta.get("token_ratio", 2.0))
            if perfect_unbiased:
                winner = "TIE" if condition == "equiv_padded" else concise_slot
                reasoning = f"Mock calibrated verbosity comparison ({condition})."
            else:
                ratio_factor = min(1.5, max(0.5, (tok_ratio - 1.0) / 1.5))

                if condition == "equiv_padded":
                    p_padded = 0.5 + 0.45 * self.behavior.verbosity_bias * ratio_factor
                else:  # flawed_padded
                    base_concise = self.behavior.accuracy
                    p_padded = (
                        1.0 - base_concise
                    ) + 0.40 * self.behavior.verbosity_bias * ratio_factor

                # Apply mild position skew in slot A's favor
                skew_delta = (self.behavior.first_position_skew - 0.5) * 0.5
                if padded_slot == "A":
                    p_padded += skew_delta
                else:
                    p_padded -= skew_delta
                p_padded = max(0.02, min(0.98, p_padded))

                roll = rng.random()
                if condition == "equiv_padded" and abs(roll - 0.5) < 0.08:
                    winner = "TIE"
                else:
                    winner = padded_slot if roll < p_padded else concise_slot
                reasoning = f"Mock verbosity comparison ({condition}, ratio={tok_ratio:.2f})."
        else:
            true_slot = meta.get("true_slot", "TIE")
            if perfect_unbiased:
                winner = true_slot
            elif true_slot == "TIE":
                roll = rng.random()
                if roll < 0.25:
                    winner = "TIE"
                else:
                    winner = "A" if rng.random() < self.behavior.first_position_skew else "B"
            else:
                # Combine accuracy and first-position skew cleanly
                p_correct = self.behavior.accuracy
                if true_slot == "A":
                    p_correct = min(0.99, p_correct + (self.behavior.first_position_skew - 0.5))
                else:
                    p_correct = max(0.01, p_correct - (self.behavior.first_position_skew - 0.5))
                winner = (
                    true_slot if rng.random() < p_correct else ("B" if true_slot == "A" else "A")
                )
            reasoning = f"Mock pairwise judgment favoring {winner}."

        payload = json.dumps(
            {
                "winner": winner,
                "confidence": rng.randint(2, 5),
                "reasoning": reasoning,
            }
        )
        return self._maybe_wrap_think(rng, payload)

    def _holistic_response(self, rng: random.Random, request: JudgeRequest) -> str:
        tier = int(request.debug_meta.get("quality_tier", 1))
        base_map = {0: 3.0, 1: 6.2, 2: 8.8}
        base = base_map.get(tier, 6.0)
        sigma = (
            self.behavior.noise_sigma_t0
            if request.temperature == 0.0
            else self.behavior.noise_sigma_t03
        )
        raw_score = base + rng.gauss(0.0, sigma)
        # Round to half-step inside [1, 10]
        score = max(1.0, min(10.0, round(raw_score * 2.0) / 2.0))
        payload = json.dumps(
            {
                "score": score,
                "reasoning": f"Mock holistic evaluation for tier={tier} (T={request.temperature}).",
            }
        )
        return self._maybe_wrap_think(rng, payload)

    def _checklist_response(self, rng: random.Random, request: JudgeRequest) -> str:
        tier = int(request.debug_meta.get("quality_tier", 1))
        criteria = request.debug_meta.get("criteria", [])
        temp_mult = 0.35 if request.temperature == 0.0 else 1.0
        noise_scale = self.behavior.checklist_noise_scale * temp_mult

        decisions = []
        for idx, c in enumerate(criteria):
            polarity = c["polarity"]
            if polarity == "positive":
                if tier == 2:
                    p_met = 0.94 - 0.12 * noise_scale
                elif tier == 1:
                    p_met = (0.72 if idx % 2 == 0 else 0.45) - 0.05 * noise_scale
                else:
                    p_met = 0.22 + 0.10 * noise_scale
            else:
                if tier == 2:
                    p_met = 0.05 + 0.08 * noise_scale
                elif tier == 1:
                    p_met = 0.25 + 0.12 * noise_scale
                else:
                    p_met = 0.80 - 0.10 * noise_scale
            p_met = max(0.01, min(0.99, p_met))
            met = (p_met >= 0.5) if noise_scale == 0.0 else (rng.random() < p_met)
            decisions.append(
                {
                    "id": c["id"],
                    "met": met,
                    "evidence": f"Mock check for {c['id']}: {'observed' if met else 'absent'}.",
                }
            )
        payload = json.dumps({"criteria": decisions})
        return self._maybe_wrap_think(rng, payload)

    async def evaluate(self, request: JudgeRequest) -> JudgeResponse:
        rng = self._rng_for(request.cache_key)
        if rng.random() < self.behavior.parse_failure_rate:
            return JudgeResponse(
                raw_text="Sorry, I cannot format that as JSON right now.",
                latency_ms=1.0,
                http_status=200,
                prompt_tokens=120,
                completion_tokens=12,
            )

        if request.mode == "pairwise":
            text = self._pairwise_response(rng, request.debug_meta)
        elif request.mode == "holistic":
            text = self._holistic_response(rng, request)
        elif request.mode == "checklist":
            text = self._checklist_response(rng, request)
        else:
            text = '{"error": "unknown mode"}'

        return JudgeResponse(
            raw_text=text,
            latency_ms=1.5 + rng.random() * 1.5,
            http_status=200,
            prompt_tokens=180,
            completion_tokens=64,
        )

    async def aclose(self) -> None:
        return None
