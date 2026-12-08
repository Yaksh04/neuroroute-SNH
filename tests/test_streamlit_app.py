import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import streamlit_app, trace_view
from app.trace_view import from_benchmark, graph_dot, project_costs
from neuroroute import config, retriever

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


@pytest.mark.parametrize(
    "entrypoint", [APP, APP.parents[1] / "deploy/streamlit_app.py"]
)
def test_replay_launch_without_repository_on_import_path(entrypoint: Path):
    script = """
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

entrypoint = Path(sys.argv[1])
assert entrypoint.parents[1] not in {Path(path).resolve() for path in sys.path if path}
app = AppTest.from_file(str(entrypoint), default_timeout=25).run()
assert not app.exception and app.get('graphviz_chart')
app.sidebar.radio[0].set_value('Compare').run()
assert not app.exception and app.get('graphviz_chart')
app.sidebar.radio[0].set_value('Results').run()
assert not app.exception and app.get('image')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(entrypoint)],
        cwd=APP.parents[1],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_live_dashboard_prepares_index_on_a_fresh_host(tmp_path, monkeypatch):
    starter = tmp_path / "data/corpus/starter.jsonl"
    squad = tmp_path / "data/raw/squad_contexts.jsonl"
    starter.parent.mkdir(parents=True)
    squad.parent.mkdir(parents=True)
    starter.write_text('{"id":"demo","text":"Starter passage"}\n', encoding="utf-8")
    squad.write_text('{"id":"squad","text":"Dataset passage"}\n', encoding="utf-8")
    built = object()

    def build(documents, path):
        assert [document.source_id for document in documents] == ["demo", "squad"]
        assert path == tmp_path / "data/cache/dashboard/corpus.faiss.npz"
        return built

    monkeypatch.setattr(retriever.Retriever, "build", build)
    assert streamlit_app._live_retriever(tmp_path) is built


def test_replay_comparison_and_results_without_provider_config(monkeypatch):
    def unexpected_config(*args, **kwargs):
        pytest.fail("Replay and Results should work without provider configuration")

    monkeypatch.setattr(config, "load_config", unexpected_config)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    assert app.sidebar.radio[1].value == "Replay"
    assert any(caption.value.startswith("Replayed") for caption in app.caption)
    assert app.get("graphviz_chart")
    assert [header.value for header in app.subheader] == [
        "Execution graph",
        "Final answer",
    ]

    app.sidebar.radio[0].set_value("Compare").run()
    assert not app.exception
    assert {
        "**Always small**",
        "**Always large**",
        "**Fixed pipeline**",
        "**NeuroRoute**",
    } <= {markdown.value for markdown in app.markdown}

    app.sidebar.radio[0].set_value("Results").run()
    assert not app.exception
    assert app.get("image")
    assert ["10,000", "1,000,000"] == app.dataframe[-1].value["Queries"].tolist()
    assert app.selectbox[1].value == "v2"
    assert {"v1 accuracy", "v2 accuracy"} <= set(app.dataframe[0].value.columns)
    captions = " ".join(element.value for element in app.caption)
    assert "live-test-2026-12-06.rescored" in captions
    assert "document-routing-full-2026-12-08" in captions


def test_results_numbers_follow_saved_summaries(monkeypatch):
    def read_summary(path):
        frozen = path.parent.name == trace_view.FROZEN_REPORT
        return [
            {
                "system": system,
                "difficulty_label": "overall",
                "count": "13" if frozen else "7",
                "accuracy": str(correct / 13) if frozen else "0",
                "rescored_accuracy": "" if frozen else str(correct / 7),
                "average_cost_usd": cost,
                "average_latency_s": "5.432" if frozen else "8.765",
                "p95_latency_s": "9.876" if frozen else "12.345",
            }
            for system, correct, cost in (
                (
                    "fixed_pipeline",
                    11 if frozen else 4,
                    "0.0031" if frozen else "0.0039",
                ),
                ("neuroroute", 10 if frozen else 3, "0.0017" if frozen else "0.0021"),
            )
        ]

    def read_settings(path):
        if path.name in ("selected.yaml", "conditional.yaml"):
            return {"estimator": "fixture_eval"}
        if path.name == "settings.yaml":
            return {"estimator": "fixture_live"}
        return {"estimator": "other"}

    monkeypatch.setattr(trace_view, "read_summary", read_summary)
    monkeypatch.setattr(trace_view, "_read_settings", read_settings)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.sidebar.radio[0].set_value("Results").run()
    assert not app.exception
    assert any(
        all(
            value in element.value
            for value in ("fixture_eval", "conditional", "fixture_live")
        )
        for element in app.markdown
    )
    row = app.dataframe[0].value.set_index("System").loc["NeuroRoute"]
    assert row.to_dict() == {
        "v1 accuracy": "42.9% (3/7)",
        "v1 mean cost": "$0.002100",
        "v1 mean latency": "8.765 s",
        "v1 p95 latency": "12.345 s",
        "v2 accuracy": "76.9% (10/13)",
        "v2 mean cost": "$0.001700",
        "v2 mean latency": "5.432 s",
        "v2 p95 latency": "9.876 s",
    }
    assert app.dataframe[-1].value["Net savings"].tolist() == [
        "+14.00 USD",
        "+1,400.00 USD",
    ]
    app.selectbox[1].set_value("v1").run()
    assert not app.exception
    assert app.dataframe[-1].value["Net savings"].tolist() == [
        "+18.00 USD",
        "+1,800.00 USD",
    ]


def test_results_rendering_has_no_literal_measurements():
    measurement = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%|\b\d+/\d+\b|\$\d+\.\d+")
    for path, functions in (
        (
            APP,
            {
                "_results",
                "_cost_at_scale",
                "_benchmark_highlights",
                "_benchmark_diagnostics",
            },
        ),
        (APP.with_name("trace_view.py"), {"evaluation_table", "project_costs"}),
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in functions
        ]
        assert {node.name for node in found} == functions
        for function in found:
            assert not any(
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and measurement.search(node.value)
                for node in ast.walk(function)
            ), function.name


def test_replay_preset_exposes_escalation_and_budget():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    next(button for button in app.button if button.label == "Escalation").click().run()
    assert not app.exception
    assert app.text_area[0].value.startswith("How many eight-digit integers")
    attempt = next(box for box in app.selectbox if box.label == "Execution attempt")
    assert attempt.options == ["Initial plan", "Escalation 1 · Add retrieval"]
    attempt.set_value(1).run()
    assert not app.exception and app.get("graphviz_chart")
    assert any(caption.value == "Stop reason · Max cost" for caption in app.caption)
    assert {"Node", "Depends on", "Status", "Latency", "Cost"} <= set(
        app.dataframe[0].value.columns
    )
    assert "Retrieval" in app.dataframe[0].value["Node"].tolist()


def test_legacy_archive_does_not_invent_graph_edges_or_confidence():
    trace = from_benchmark(
        {
            "prediction": "A",
            "confidence": 0.7,
            "nodes": [{"node": "llm", "latency_s": 0.2, "cost_usd": 0.01}],
        }
    )
    attempt = trace.attempts[0]
    assert not attempt.has_plan
    assert attempt.confidence is None
    assert trace.confidence == 0.7
    assert attempt.nodes[0].status == "recorded"
    assert "->" not in graph_dot(attempt)
    assert project_costs(adaptive=0.001, baseline=0.002) == [
        (10_000, 20, 10, 10),
        (1_000_000, 2000, 1000, 1000),
    ]
