"""VL-JEPA-inspired hybrid selective judge client.

Scores every evaluation item in latent energy space first and escalates to a
generative LLM judge only when ``latent_margin < confidence_threshold_tau``
(or when ``escalate_checklist_always`` is enabled for checklist items).
"""

from __future__ import annotations

from llm_judge_harness.clients.base import JudgeClient, JudgeRequest, JudgeResponse
from llm_judge_harness.clients.jepa_latent import JepaLatentJudgeClient
from llm_judge_harness.config import HybridSelectiveConfig


class HybridSelectiveJudgeClient:
    """Two-stage selective judge combining fast latent screening with LLM escalation."""

    def __init__(
        self,
        *,
        latent_client: JepaLatentJudgeClient,
        fallback_client: JudgeClient,
        hybrid_config: HybridSelectiveConfig,
    ) -> None:
        self.latent_client = latent_client
        self.fallback_client = fallback_client
        self.hybrid_config = hybrid_config

    async def evaluate(self, request: JudgeRequest) -> JudgeResponse:
        latent_resp = await self.latent_client.evaluate(request)
        telemetry = dict(latent_resp.telemetry)
        margin = float(telemetry.get("latent_margin") or 0.0)
        force_checklist = (
            self.hybrid_config.escalate_checklist_always and request.mode == "checklist"
        )
        should_escalate = force_checklist or (margin < self.hybrid_config.confidence_threshold_tau)

        if not should_escalate:
            telemetry["inference_mode"] = "hybrid_latent_fastpath"
            telemetry["escalated_to_llm"] = False
            return JudgeResponse(
                raw_text=latent_resp.raw_text,
                latency_ms=latent_resp.latency_ms,
                http_status=latent_resp.http_status,
                prompt_tokens=latent_resp.prompt_tokens,
                completion_tokens=0,
                error=latent_resp.error,
                telemetry=telemetry,
            )

        llm_resp = await self.fallback_client.evaluate(request)
        telemetry["inference_mode"] = "hybrid_llm_escalated"
        telemetry["escalated_to_llm"] = True
        telemetry["decoded_tokens_saved"] = 0
        return JudgeResponse(
            raw_text=llm_resp.raw_text,
            latency_ms=latent_resp.latency_ms + llm_resp.latency_ms,
            http_status=llm_resp.http_status,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            error=llm_resp.error,
            telemetry=telemetry,
        )

    async def aclose(self) -> None:
        await self.latent_client.aclose()
        await self.fallback_client.aclose()
