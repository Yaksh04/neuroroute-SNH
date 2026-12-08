from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.trace_view import from_benchmark, graph_dot, project_costs
from neuroroute import config

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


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
    assert "Rescored accuracy" in app.dataframe[0].value.columns

    app.selectbox[0].set_value("sampling-mixed-2026-12-08").run()
    assert not app.exception
    assert app.get("image")
    table = app.dataframe[0].value
    assert table["Items"].tolist() == ["18"] * 4
    assert "Accuracy" in table.columns
    assert "Rescored accuracy" not in table.columns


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
