import pytest

from neuroroute.confidence import ConfidenceSignals, collect_signals, combine_confidence
from neuroroute.types import BudgetSpec, ExecutionPlan, NodeResult, PlanNode, RunTrace


def test_combines_observed_signals_and_keeps_missing_features() -> None:
    signals = ConfidenceSignals(self_reported=0.8, self_consistency=0.4)
    assert signals.features() == {
        "self_reported": 0.8,
        "self_consistency": 0.4,
        "retrieval": None,
        "verifier": None,
    }
    assert combine_confidence(
        signals,
        {
            "self_reported": 0.5,
            "self_consistency": 0.25,
            "retrieval": 0.1,
            "verifier": 0.15,
        },
    ) == pytest.approx(2 / 3)
    assert combine_confidence(ConfidenceSignals(), {}) == 0.0


def test_extracts_agreement_retrieval_and_verifier_signals() -> None:
    plan = ExecutionPlan(
        [
            PlanNode("llm", "llm"),
            PlanNode("sample_1", "sample"),
            PlanNode("sample_2", "sample"),
        ],
        BudgetSpec(1.0, 1.0, 0),
    )
    trace = RunTrace(
        "A question",
        plan,
        node_results={
            "llm": NodeResult("  Paris. ", extra={"confidence": 0.9}),
            "sample_1": NodeResult("PARIS"),
            "sample_2": NodeResult("Lyon"),
            "retriever": NodeResult(
                "Reference", extra={"matches": [("Reference", -0.2, "ref")]}
            ),
            "verifier": NodeResult("contradicts", extra={"confidence": 0.8}),
        },
    )

    signals = collect_signals(trace)

    assert signals.self_reported == 0.9
    assert signals.self_consistency == 0.5
    assert signals.retrieval == 0.0
    assert signals.verifier == pytest.approx(0.1)
