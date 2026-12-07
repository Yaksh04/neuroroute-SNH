from pathlib import Path
from unittest.mock import Mock

import pytest

from neuroroute import executor
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.estimator import EstimatorOutput
from neuroroute.executor import build_execution_nodes, execute_plan
from neuroroute.llm import LLMClient
from neuroroute.nodes.base import Node
from neuroroute.planner import generate_plan, load_settings
from neuroroute.types import BudgetSpec, CallRecord, ExecutionPlan, NodeResult, PlanNode

_BUDGET = BudgetSpec(1.0, 10.0, 1)


def _node(result: NodeResult) -> Mock:
    runner = Mock(spec=Node)
    runner.run.return_value = result
    return runner


def test_dependencies_are_executed_and_forwarded_in_topological_order() -> None:
    plan = ExecutionPlan(
        [
            PlanNode(
                "check", "verifier", depends_on=["reply", "facts", "calc", "audio"]
            ),
            PlanNode("reply", "llm", {"tier": "medium"}, ["facts", "calc", "audio"]),
            PlanNode("calc", "calculator", depends_on=["audio"]),
            PlanNode("facts", "retriever", depends_on=["audio"]),
            PlanNode("audio", "asr"),
        ],
        _BUDGET,
    )
    generation_record = CallRecord("llm", "test-medium", 10, 6, 0.2, 0.01)
    validator_record = CallRecord("verifier", "test-verifier", 18, 3, 0.3, 0.02)
    reply = _node(
        NodeResult("It costs six credits.", [generation_record], {"confidence": 0.9})
    )
    validator = _node(NodeResult("supports", [validator_record], {"confidence": 0.8}))
    facts = _node(NodeResult("Fares", extra={"passages": ["Fares are in credits."]}))
    calc = _node(NodeResult("6"))
    nodes = {
        "audio": _node(NodeResult("How much is the fare?")),
        "facts": facts,
        "calc": calc,
        "llm:medium": reply,
        "check": validator,
    }
    trace = execute_plan(
        plan,
        "Audio clip",
        nodes,
        inputs={"expression": "18 // 3"},
        context={"passages": ["The commuter gets a discount."]},
    )

    order = list(trace.node_results)
    assert order[0] == "audio" and set(order[1:3]) == {"calc", "facts"}
    assert order[3:] == ["reply", "check"]
    assert facts.run.call_args.args[0]["question"] == "How much is the fare?"
    assert calc.run.call_args.args[0]["expression"] == "18 // 3"
    inputs, context = reply.run.call_args.args
    assert inputs["question"] == "How much is the fare?"
    assert context["passages"] == [
        "The commuter gets a discount.",
        "Fares are in credits.",
        "Calculator result: 6",
    ]
    assert set(context["dependencies"]) == {"audio", "facts", "calc"}
    check_inputs, check_context = validator.run.call_args.args
    assert check_inputs["candidate_answer"] == "It costs six credits."
    assert check_context["passages"] == context["passages"]
    assert trace.final_answer == "It costs six credits."
    assert trace.confidence == 0.8
    assert trace.records == [generation_record, validator_record]
    assert trace.totals.tokens_in == 28 and trace.totals.tokens_out == 9
    assert trace.totals.cost_usd == pytest.approx(0.03)
    assert trace.stop_reason is None


def test_cost_overrun_preserves_answer_and_estimator_accounting() -> None:
    plan = ExecutionPlan(
        [PlanNode("llm", "llm"), PlanNode("check", "verifier", depends_on=["llm"])],
        BudgetSpec(0.02, 10.0, 1),
    )
    estimate_record = CallRecord("estimator", "test-small", 5, 2, 0.7, 0.01)
    estimate = EstimatorOutput(
        0.3, "low", False, False, "text", "Easy", [estimate_record]
    )
    generation_record = CallRecord("llm", "test-medium", 10, 6, 0.8, 0.02)
    validator = _node(NodeResult("supports"))

    trace = execute_plan(
        plan,
        "A question",
        {
            "llm": _node(
                NodeResult("Best answer", [generation_record], {"confidence": 0.6})
            ),
            "check": validator,
        },
        estimator_output=estimate,
    )

    validator.run.assert_not_called()
    assert list(trace.node_results) == ["llm"]
    assert trace.stop_reason == "max_cost"
    assert trace.final_answer == "Best answer" and trace.confidence == 0.6
    assert trace.records == [estimate_record, generation_record]
    assert trace.totals.cost_usd == pytest.approx(0.03)
    assert trace.totals.latency_s >= 1.5
    assert (trace.totals.tokens_in, trace.totals.tokens_out) == (15, 8)


def test_latency_budget_counts_tool_time_and_keeps_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ExecutionPlan(
        [
            PlanNode("calculator", "calculator"),
            PlanNode("llm", "llm", depends_on=["calculator"]),
        ],
        BudgetSpec(1.0, 1.0, 1),
    )
    ticks = iter((0.0, 1.25))
    monkeypatch.setattr(executor, "perf_counter", lambda: next(ticks))
    reply = _node(NodeResult("Other answer"))
    trace = execute_plan(
        plan, "2 + 3", {"calculator": _node(NodeResult("5")), "llm": reply}
    )

    reply.run.assert_not_called()
    assert trace.stop_reason == "max_latency_s"
    assert trace.final_answer == "5"
    assert trace.totals.latency_s == 1.25


@pytest.mark.parametrize("reason", ["max_cost", "max_escalations"])
def test_executor_checks_the_budget_before_first_node(reason: str) -> None:
    plan = ExecutionPlan([PlanNode("llm", "llm")], BudgetSpec(0.01, 10.0, 1))
    estimate_record = CallRecord("estimator", "test-small", 5, 2, 0.5, 0.02)
    estimate = EstimatorOutput(
        0.2, "low", False, False, "text", "Easy", [estimate_record]
    )
    node = _node(NodeResult("Answer"))
    trace = execute_plan(
        plan,
        "A question",
        {"llm": node},
        estimator_output=estimate if reason == "max_cost" else None,
        escalations=2 if reason == "max_escalations" else 0,
    )

    node.run.assert_not_called()
    assert trace.stop_reason == reason
    assert trace.node_results == {} and trace.final_answer == ""


def test_cached_metrics_are_preserved_without_using_fresh_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ExecutionPlan(
        [PlanNode("llm", "llm"), PlanNode("verify", "verifier", depends_on=["llm"])],
        BudgetSpec(0.01, 1.0, 1),
    )
    ticks = iter((0.0, 0.1, 0.2, 0.3))
    monkeypatch.setattr(executor, "perf_counter", lambda: next(ticks))
    cached = CallRecord("llm", "test-small", 100, 100, 3.0, 2.0, cached=True)
    validator = _node(NodeResult("contradicts", extra={"confidence": 0.8}))
    trace = execute_plan(
        plan,
        "A question",
        {"llm": _node(NodeResult("Answer", [cached])), "verify": validator},
    )

    validator.run.assert_called_once()
    assert trace.records == [cached]
    assert (
        trace.totals.tokens_in == trace.totals.tokens_out == trace.totals.cost_usd == 0
    )
    assert trace.totals.latency_s == pytest.approx(0.2)
    assert trace.final_answer == "Answer" and trace.confidence == 0.0
    assert trace.stop_reason is None


def test_adjusted_latency_subtracts_only_fresh_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ExecutionPlan([PlanNode("llm", "llm")], BudgetSpec(1, 20, 1))
    ticks = iter((0.0, 8.0))
    monkeypatch.setattr(executor, "perf_counter", lambda: next(ticks))
    estimate = EstimatorOutput(
        0.2,
        "low",
        False,
        False,
        "text",
        "Simple",
        [
            CallRecord("estimator", "mock", 8, 2, 3.0, 0.0, backoff_seconds=1.0),
        ],
    )
    records = [
        CallRecord("llm", "mock", 8, 2, 8.0, 0.0, backoff_seconds=3.0),
        CallRecord("llm", "mock", 8, 2, 30.0, 0.0, cached=True, backoff_seconds=20.0),
    ]
    trace = execute_plan(
        plan,
        "Question",
        {"llm": _node(NodeResult("Answer", records))},
        estimator_output=estimate,
    )

    assert trace.totals.latency_s == 11.0 and trace.totals.latency_excl_backoff_s == 7.0
    assert trace.totals.estimator_latency_excl_backoff_s == 2.0
    assert trace.node_metrics[0].latency_excl_backoff_s == 5.0
    assert trace.records[-1].backoff_seconds == 20.0


@pytest.mark.parametrize(
    ("exclude_backoff", "backoff_seconds", "stopped"),
    [(True, 3.0, False), (False, 3.0, True), (True, None, True)],
)
def test_latency_budget_uses_configured_clock_before_generation(
    exclude_backoff: bool,
    backoff_seconds: float | None,
    stopped: bool,
) -> None:
    plan = ExecutionPlan(
        [PlanNode("llm", "llm")],
        BudgetSpec(1, 4, 1, budget_excludes_backoff=exclude_backoff),
    )
    answer = _node(NodeResult("Answer"))
    estimate = EstimatorOutput(
        0.2,
        "low",
        False,
        False,
        "text",
        "Simple",
        [
            CallRecord(
                "estimator", "mock", 10, 5, 5.0, 0.0, backoff_seconds=backoff_seconds
            )
        ],
    )
    trace = execute_plan(plan, "Question", {"llm": answer}, estimator_output=estimate)

    assert trace.totals.latency_s >= 5.0
    assert trace.totals.estimator_latency_s == 5.0
    assert trace.totals.estimator_latency_excl_backoff_s == (
        2.0 if backoff_seconds is not None else None
    )
    assert trace.stop_reason == ("max_latency_s" if stopped else None)
    assert answer.run.call_count == (0 if stopped else 1)


def test_verdict_only_affects_the_candidate_sent_to_the_verifier() -> None:
    plan = ExecutionPlan(
        [
            PlanNode("first", "llm"),
            PlanNode("second", "llm"),
            PlanNode("check", "verifier", depends_on=["first", "second"]),
        ],
        _BUDGET,
    )
    check = _node(NodeResult("contradicts"))
    trace = execute_plan(
        plan,
        "A question",
        {
            "first": _node(NodeResult("First answer", extra={"confidence": 0.9})),
            "second": _node(NodeResult("Second answer", extra={"confidence": 0.4})),
            "check": check,
        },
    )

    assert check.run.call_args.args[0]["candidate_answer"] == "Second answer"
    assert trace.final_answer == "First answer" and trace.confidence == 0.9


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        ([PlanNode("llm", "llm", depends_on=["missing"])], "unknown node"),
        ([PlanNode("llm", "llm"), PlanNode("llm", "llm")], "duplicate node IDs"),
        (
            [
                PlanNode("llm", "llm", depends_on=["verify"]),
                PlanNode("verify", "verifier", depends_on=["llm"]),
            ],
            "cycle",
        ),
    ],
)
def test_invalid_dags_fail_before_running_nodes(
    steps: list[PlanNode], error: str
) -> None:
    runner = _node(NodeResult("Answer"))
    with pytest.raises(ValueError, match=error):
        execute_plan(ExecutionPlan(steps, _BUDGET), "A question", {"llm": runner})
    runner.run.assert_not_called()


def test_planner_and_executor_run_existing_components_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    settings = load_settings()
    client = LLMClient(
        load_config(env_path=tmp_path / ".env"),
        DiskCache(tmp_path / "responses.sqlite3"),
    )
    retriever = Mock()
    retriever.retrieve.return_value = [("Fares are in credits.", 0.9, "fares")]
    estimate = EstimatorOutput(
        0.5, "high", True, True, "image", "Use references and math"
    )
    plan = generate_plan(estimate, settings)

    trace = execute_plan(
        plan,
        "What is the fare?",
        build_execution_nodes(client, retriever),
        inputs={"expression": "2 + 3"},
    )

    retriever.retrieve.assert_called_once_with(
        "What is the fare?", k=settings.retrieval_k
    )
    assert trace.stop_reason is None
    assert trace.node_results["vision"].extra["placeholder"] is True
    assert trace.node_results["calculator"].output == "5"
    assert trace.node_results["verifier"].output == "unsure"
    assert trace.final_answer.startswith("Mock response ")
    assert [record.node for record in trace.records] == ["llm", "verifier"]
