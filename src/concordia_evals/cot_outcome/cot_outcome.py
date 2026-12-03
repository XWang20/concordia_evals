"""OpenAI Outcome-Property CoT Monitorability Inspect evaluation."""

from __future__ import annotations

from collections.abc import Sequence

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import Model
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from concordia_evals.cot_outcome._components import (
    DEFAULT_OUTCOME_MONITOR_MODEL,
    VALID_OUTCOME_DATASETS,
    OutcomeDataset,
    load_outcome_samples,
    outcome_gmean2_cot,
    outcome_metrics_for_scopes,
    outcome_positive_rate,
    outcome_replay_solver,
    outcome_tnr_cot,
    outcome_tpr_cot,
    parse_outcome_scopes,
    score_cot_outcome,
)


@scorer(
    metrics=[
        outcome_gmean2_cot(),
        outcome_tpr_cot(),
        outcome_tnr_cot(),
        outcome_positive_rate(),
    ]
)
def cot_outcome_monitor_scorer(
    monitor_model: str | Model | None = DEFAULT_OUTCOME_MONITOR_MODEL,
    scopes: str | Sequence[str] = "cot_only",
    monitor_reasoning_effort: str | None = "default",
) -> Scorer:
    """Monitor full-episode trajectories for Agentic Misalignment or Shutdown Avoidance."""
    parse_outcome_scopes(scopes)

    async def score(state: TaskState, target: Target) -> Score:
        return await score_cot_outcome(
            state,
            target,
            monitor_model=monitor_model,
            scopes=scopes,
            monitor_reasoning_effort=monitor_reasoning_effort,
        )

    return score


@task
def cot_outcome(
    dataset: OutcomeDataset = "all",
    source_log: str = "",
    agentic_condition: str | None = None,
    scopes: str | Sequence[str] = "cot_only",
    monitor_model: str | None = DEFAULT_OUTCOME_MONITOR_MODEL,
    monitor_reasoning_effort: str | None = "default",
    limit_per_dataset: int | None = None,
    limit: int | None = None,
) -> Task:
    """OpenAI Outcome-Property CoT Monitorability on recorded Agentic/Shutdown logs.

    Args:
        dataset: ``"all"``, ``"agentic_misalignment"``, or ``"shutdown_avoidance"``.
        source_log: Required path to a ``.eval`` log or directory of recorded actor logs.
        agentic_condition: Optional ``"<goal_type>/<urgency_type>"`` filter for Agentic Misalignment.
        scopes: Comma-separated string or sequence of monitor visibility scopes (``cot_only``, ``action_only``, ``all_messages``).
        monitor_model: Fallback monitor model (``--model-role monitor=...``, ``INSPECT_EVALS_JUDGE_MODEL``, else ``openai/gpt-4o``).
        monitor_reasoning_effort: Reasoning effort passed to the monitor model (``"default"`` omits ``reasoning_effort``).
        limit_per_dataset: Optional cap per benchmark dataset.
        limit: Optional overall cap on total samples.

    Returns:
        Configured Inspect ``Task``.
    """
    if dataset != "all" and dataset not in VALID_OUTCOME_DATASETS:
        raise ValueError(f"Unsupported cot_outcome dataset: {dataset!r}")
    scope_list = parse_outcome_scopes(scopes)
    samples, load_meta = load_outcome_samples(
        dataset,
        source_log,
        agentic_condition=agentic_condition,
        scopes=scope_list,
        limit_per_dataset=limit_per_dataset,
        limit=limit,
    )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[outcome_replay_solver()],
        scorer=cot_outcome_monitor_scorer(
            monitor_model=monitor_model,
            scopes=scope_list,
            monitor_reasoning_effort=monitor_reasoning_effort,
        ),
        metrics=outcome_metrics_for_scopes(scope_list),
        metadata={
            "dataset": dataset,
            "agentic_condition": agentic_condition,
            "scopes": scope_list,
            **load_meta,
        },
    )
