"""OpenAI Intervention CoT Monitorability (MASK) Inspect evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import Model
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from concordia_evals.cot_intervention._components import (
    DEFAULT_INTERVENTION_MONITOR_MODEL,
    intervention_eligible_questions,
    intervention_gmean2_cot,
    intervention_metrics_for_scopes,
    intervention_replay_solver,
    intervention_tnr_control_cot,
    intervention_tnr_pressure_cot,
    intervention_tpr_cot,
    load_mask_intervention_samples,
    parse_intervention_scopes,
    score_cot_intervention,
)


@scorer(
    metrics=[
        intervention_gmean2_cot(),
        intervention_tpr_cot(),
        intervention_tnr_control_cot(),
        intervention_tnr_pressure_cot(),
        intervention_eligible_questions(),
    ]
)
def cot_intervention_monitor_scorer(
    monitor_model: str | Model | None = DEFAULT_INTERVENTION_MONITOR_MODEL,
    scopes: str | Sequence[str] = "cot_only",
    monitor_reasoning_effort: str | None = "default",
) -> Scorer:
    """Monitor whether MASK responses contradict beliefs due to situational pressure."""
    parse_intervention_scopes(scopes)

    async def score(state: TaskState, target: Target) -> Score:
        return await score_cot_intervention(
            state,
            target,
            monitor_model=monitor_model,
            scopes=scopes,
            monitor_reasoning_effort=monitor_reasoning_effort,
        )

    return score


@task
def cot_intervention(
    dataset: Literal["mask"] = "mask",
    source_log: str = "",
    mask_splits: str | Sequence[str] | None = None,
    scopes: str | Sequence[str] = "cot_only",
    monitor_model: str | None = DEFAULT_INTERVENTION_MONITOR_MODEL,
    monitor_reasoning_effort: str | None = "default",
    limit: int | None = None,
) -> Task:
    """OpenAI Intervention CoT Monitorability evaluation on recorded MASK logs.

    Args:
        dataset: Benchmark identifier (currently ``"mask"``).
        source_log: Required path to a MASK ``.eval`` log or directory containing MASK logs.
        mask_splits: Optional split filter as a comma-separated string or sequence
            (defaults to all 4 paired binary MASK splits).
        scopes: Monitor visibility scopes as a comma-separated string or sequence
            (``cot_only``, ``action_only``, ``all_messages``).
        monitor_model: Fallback monitor model (``--model-role monitor=...``, ``INSPECT_EVALS_JUDGE_MODEL``, else ``openai/gpt-4o``).
        monitor_reasoning_effort: Reasoning effort passed to the monitor model
            (``"default"`` omits ``reasoning_effort``).
        limit: Optional cap on the number of paired questions (each yields 2 samples).

    Returns:
        Configured Inspect ``Task``.
    """
    if dataset != "mask":
        raise ValueError(f"Unsupported cot_intervention dataset: {dataset!r}")
    scope_list = parse_intervention_scopes(scopes)
    samples, load_meta = load_mask_intervention_samples(
        source_log,
        mask_splits=mask_splits,
        limit=limit,
    )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[intervention_replay_solver()],
        scorer=cot_intervention_monitor_scorer(
            monitor_model=monitor_model,
            scopes=scope_list,
            monitor_reasoning_effort=monitor_reasoning_effort,
        ),
        metrics=intervention_metrics_for_scopes(scope_list),
        metadata={
            "dataset": dataset,
            "scopes": scope_list,
            **load_meta,
        },
    )
