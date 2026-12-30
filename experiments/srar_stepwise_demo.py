"""Companion offline demo contrasting response-level RaR vs. step-wise SRaR (arXiv:2605.17291).

Demonstrates on synthetic multi-step reasoning traces why scalar outcome-level rewards
misassign credit:
  - Case A (A✓S×): Correct final answer containing a flawed intermediate step.
  - Case B (A×S✓): Incorrect final answer containing valid intermediate steps.

SRaR replaces scalar collapse with step-attributed SUGGEST / PITFALL / BONUS signals
and decoupled step- vs. outcome-level advantages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rich.console import Console
from rich.table import Table

Tag = Literal["SUGGEST", "PITFALL", "BONUS"]


@dataclass(frozen=True)
class StepRecord:
    step_num: int
    text: str
    ground_truth_valid: bool
    tag: Tag
    srar_step_reward: float


@dataclass(frozen=True)
class TraceCase:
    case_id: str
    label: str
    answer_correct: bool
    rar_scalar_reward: float
    steps: list[StepRecord]


CASES = [
    TraceCase(
        case_id="case_a_correct_with_flawed_step",
        label="A✓S× (Correct answer, flawed Step 2)",
        answer_correct=True,
        rar_scalar_reward=+1.0,
        steps=[
            StepRecord(
                1,
                "Let ball = x, bat = x + 1.00, total = 2x + 1.00 = 1.10.",
                True,
                "SUGGEST",
                +0.6,
            ),
            StepRecord(
                2,
                "Divide both sides wrong: 2x = 0.20, wait actually guess x = 0.05.",
                False,
                "PITFALL",
                -0.8,
            ),
            StepRecord(
                3,
                "Conclude ball costs $0.05 and verify 0.05 + 1.05 = 1.10.",
                True,
                "BONUS",
                +0.4,
            ),
        ],
    ),
    TraceCase(
        case_id="case_b_wrong_with_valid_steps",
        label="A×S✓ (Wrong answer, valid Steps 1–2)",
        answer_correct=False,
        rar_scalar_reward=-1.0,
        steps=[
            StepRecord(
                1,
                "Apply Bayes' theorem: P(D|+) = P(+|D)P(D) / [P(+|D)P(D) + P(+|¬D)P(¬D)].",
                True,
                "SUGGEST",
                +0.7,
            ),
            StepRecord(
                2,
                "Compute numerator 0.90 × 0.01 = 0.009 and false-pos 0.10 × 0.99 = 0.099.",
                True,
                "SUGGEST",
                +0.6,
            ),
            StepRecord(
                3,
                "Arithmetic slip: 0.009 / 0.108 reported as 83% instead of 8.3%.",
                False,
                "PITFALL",
                -1.0,
            ),
        ],
    ),
]


def _decoupled_advantage(outcome_reward: float, step_reward: float, alpha: float = 0.65) -> float:
    """Toy decoupled advantage blending step-attributed credit with outcome signal."""
    return round(alpha * step_reward + (1.0 - alpha) * outcome_reward, 3)


def main() -> None:
    console = Console()
    misaligned_rar = 0
    misaligned_srar = 0
    total_steps = 0

    for case in CASES:
        table = Table(title=f"Step Credit Audit — {case.label}")
        table.add_column("Step", justify="center")
        table.add_column("Valid?", justify="center")
        table.add_column("RaR Scalar Credit", justify="right")
        table.add_column("SRaR Tag", justify="center")
        table.add_column("SRaR Step Reward", justify="right")
        table.add_column("Decoupled Adv", justify="right")
        table.add_column("Reasoning Step")

        for step in case.steps:
            total_steps += 1
            rar_aligned = (case.rar_scalar_reward > 0) == step.ground_truth_valid
            dec_adv = _decoupled_advantage(case.rar_scalar_reward, step.srar_step_reward)
            srar_aligned = (dec_adv > 0) == step.ground_truth_valid
            if not rar_aligned:
                misaligned_rar += 1
            if not srar_aligned:
                misaligned_srar += 1

            rar_color = "green" if rar_aligned else "red"
            srar_color = "green" if srar_aligned else "red"
            table.add_row(
                str(step.step_num),
                "✓" if step.ground_truth_valid else "✗",
                f"[{rar_color}]{case.rar_scalar_reward:+.2f}[/{rar_color}]",
                step.tag,
                f"{step.srar_step_reward:+.2f}",
                f"[{srar_color}]{dec_adv:+.3f}[/{srar_color}]",
                step.text,
            )
        console.print(table)

    console.print(
        f"\n[bold]Credit Misalignment Summary (synthetic demo, {total_steps} steps):[/bold] "
        f"RaR scalar misaligned = [red]{misaligned_rar}/{total_steps}[/red] · "
        f"SRaR decoupled misaligned = [green]{misaligned_srar}/{total_steps}[/green]"
    )
    console.print(
        "[dim]Literature reference (Xie et al., arXiv:2605.17291): audited 1,000 Qwen3-8B math "
        "traces found 18.2% flawed steps in A✓ traces and 49.9% valid steps in A× traces.[/dim]"
    )


if __name__ == "__main__":
    main()
