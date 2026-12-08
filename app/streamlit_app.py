from __future__ import annotations

import os
import sys
from dataclasses import asdict, replace
from html import escape
from itertools import chain
from mimetypes import guess_type
from pathlib import Path
from typing import TYPE_CHECKING

import altair as alt
import pandas as pd
import streamlit as st
import yaml
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parents[1]
# Streamlit can launch this file with only the entrypoint directory on its import path.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.trace_view import (
    STATUS_NAMES,
    SYSTEM_NAMES,
    AttemptView,
    ReplayCase,
    TraceView,
    evaluation_table,
    from_trace,
    graph_dot,
    load_evaluations,
    load_replays,
    money,
    number,
    percent,
    project_costs,
    seconds,
    units,
)

if TYPE_CHECKING:
    from neuroroute.orchestrator import Orchestrator
    from neuroroute.retriever import Retriever

RESULTS = ROOT / "results"
_BASELINES = ("always_small", "always_large", "fixed_pipeline")
_CHARTS = {
    "Cost vs accuracy": "cost_vs_accuracy.png",
    "Latency by difficulty": "latency_by_difficulty.png",
    "Confidence calibration": "calibration_reliability.png",
    "NeuroRoute stop reasons": "neuroroute_stop_reasons.png",
}
_PAGE_DETAILS = {
    "Workbench": (
        "Inference workbench",
        "See what each query activates, what each step costs, and why the run stops.",
    ),
    "Compare": (
        "Compare inference routes",
        "Inspect answers, execution paths, and cost for the same query.",
    ),
    "Results": (
        "Benchmark results",
        "Compare saved test runs and see how measured costs scale with traffic.",
    ),
}
_DEMO_SCENARIOS = (
    ("easy", "Direct answer", "Show an answer without retrieval."),
    ("document", "With retrieval", "Follow a transit question to its source passages."),
    ("tricky", "Escalation", "Inspect a second attempt and a budget stop."),
)
_STYLES = """
<style>
.block-container {max-width: 1360px; padding-top: 2.2rem; padding-bottom: 4rem;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {border-right: 1px solid #28334e;}
.nr-brand {display: flex; align-items: center; gap: .65rem;
    font-weight: 780; font-size: 1.22rem; letter-spacing: -.035em; color: #edf3ff;}
.nr-brand i {display: grid; place-items: center; width: 2.2rem; height: 2.2rem;
    border-radius: .68rem; background: #72e8be; color: #0b1020; font-style: normal;}
.nr-hero {position: relative; overflow: hidden; padding: 1.3rem 1.8rem 1.25rem;
    border: 1px solid #3a486d; border-radius: 1.25rem; margin-bottom: .4rem;
    background: radial-gradient(ellipse at 96% 8%, #164449 0%, transparent 60%),
        linear-gradient(120deg, #181f3b, #111a32 60%, #152a3a);}
.nr-hero::before {content: ''; position: absolute; inset: 0;
    background-image: radial-gradient(circle, #aac3ee6b .8px, transparent .8px);
    background-size: 18px 18px; mask-image: linear-gradient(105deg, transparent 44%, #000 100%);
    pointer-events: none;}
.nr-hero-content {position: relative;}
.nr-hero-head {display: flex; align-items: center; justify-content: space-between; gap: .65rem;}
.nr-hero h1 {font-size: clamp(2.05rem, 4.1vw, 3.35rem); letter-spacing: -.065em;
    line-height: 1.05; padding: 0; margin: .55rem 0 .6rem;}
.nr-hero p {margin: 0; color: #c4d2ec; font-size: 1rem; max-width: 75ch;}
.nr-kicker {color: #a4f5dc; text-transform: uppercase; letter-spacing: .15em;
    font-size: .73rem; font-weight: 760;}
.nr-pill {display: inline-block; color: #b5f7e1; background: #1d403e;
    border: 1px solid #3b6a65; padding: .26rem .65rem; border-radius: 1rem;
    font-size: .76rem; font-weight: 720; white-space: nowrap;}
.nr-pill.warning {color: #ffd1a3; background: #48321f; border-color: #8f663f;}
.nr-rail {display: flex; align-items: center; gap: .55rem; flex-wrap: wrap;
    margin-top: 1rem; color: #aab8db; font-size: .82rem;}
.nr-rail b {color: #e0e8fd; font-weight: 660;}
.nr-rail span {color: #72e8be;}
.nr-metrics {background: #151f35; border: 1px solid #303d59;
    border-radius: .8rem; padding: .5rem .8rem; margin: 0;}
.nr-metrics div {display: flex; align-items: baseline; justify-content: space-between;
    gap: .45rem; padding: .30rem 0;}
.nr-metrics div + div {border-top: 1px solid #ffffff12;}
.nr-metrics dt {color: #b5c3e0; font-size: .83rem;}
.nr-metrics dd {margin: 0; font-weight: 750; text-align: right;
    color: #eff5ff; font-variant-numeric: tabular-nums;}
.nr-kpi {min-height: 8.5rem; display: flex; flex-direction: column; gap: .25rem;
    padding: .95rem 1rem; border: 1px solid #39476a; border-radius: .92rem;
    background: linear-gradient(140deg, #192742, #151d34);}
.nr-kpi small {color: #bac9e7; font-size: .83rem;}
.nr-kpi strong {color: #f1f6ff; font-size: clamp(1.22rem, 2.8vw, 2rem);
    letter-spacing: -.035em; font-variant-numeric: tabular-nums;}
.nr-kpi span {color: #b9c7df; font-size: .79rem;}
.nr-kpi .better {color: #86f3cf;}
.nr-kpi .worse {color: #ffc790;}
.st-key-execution-graph {background: radial-gradient(ellipse at 40% 32%, #192b43, #11192c 70%);}
.st-key-run-outcome {background: linear-gradient(155deg, #152936, #11192d 45%);}
.st-key-system-neuroroute {background: linear-gradient(145deg, #1b343c, #141e32 87%);}
[data-testid="stBaseButton-primary"] {color: #101a2c;}
[data-testid="stBaseButton-primary"] p {color: inherit; font-weight: 680;}
[data-testid="stGraphVizChart"] {padding-block: .5rem;}
.nr-graph-hint {display: none;}
@media (max-width: 660px) {
    .block-container {padding: 2.1rem 1rem;}
    .nr-hero {padding: 1.15rem;}
    .nr-hero-head {flex-wrap: wrap;}
    [data-testid="stGraphVizChart"] {overflow-x: auto;}
    [data-testid="stGraphVizChart"] svg:has(.node ~ .node ~ .node) {min-width: 500px;}
    .nr-graph-hint {display: block; color: #b5c3e0; font-size: .8rem;}
}
</style>
"""


@st.cache_data(ttl=60, show_spinner=False)
def _archive() -> list[ReplayCase]:
    return load_replays(RESULTS, ROOT / "data/benchmark.jsonl")


def _hero(page: str, mode: str) -> None:
    title, detail = _PAGE_DETAILS[page]
    label = "Saved benchmark" if page == "Results" else mode
    flow = (
        '<div class="nr-rail"><b>Estimate</b><span>→</span><b>Plan</b><span>→</span>'
        "<b>Execute</b><span>→</span><b>Verify or stop</b></div>"
        if page == "Workbench"
        else ""
    )
    st.html(
        '<header class="nr-hero"><div class="nr-hero-content"><div class="nr-hero-head">'
        '<span class="nr-kicker">NeuroRoute · SNH-AI-02</span>'
        f'<span class="nr-pill">{label}</span></div><h1>{title}</h1><p>{detail}</p>{flow}</div></header>'
    )


def _secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return None
    return value if isinstance(value, str) and value.strip() else None


@st.cache_resource(show_spinner="Loading the retrieval model and index…")
def _live_retriever(root: Path) -> Retriever:
    from data.ingest import read_document_file, read_documents
    from neuroroute.retriever import DEFAULT_INDEX, Retriever

    index = root / DEFAULT_INDEX
    if index.is_file():
        return Retriever.load(index)
    dashboard_index = root / "data/cache/dashboard/corpus.faiss.npz"
    if dashboard_index.is_file():
        return Retriever.load(dashboard_index)
    documents = chain(
        read_documents(root / "data/corpus"),
        read_document_file(root / "data/raw/squad_contexts.jsonl"),
    )
    return Retriever.build(documents, dashboard_index)


def _live_runtimes() -> tuple[dict[str, Orchestrator], bool]:
    if "live_runtimes" not in st.session_state:
        from neuroroute.cache import DiskCache
        from neuroroute.config import ConfigError, ModelRegistry, load_config
        from neuroroute.llm import LLMClient
        from neuroroute.orchestrator import Orchestrator
        from neuroroute.planner import load_settings

        registry = load_config(ROOT / "config/models.yaml", ROOT / ".env")
        models = {}
        for tier in ("small", "medium", "large"):
            model = registry.get_model(tier)
            models[tier] = replace(
                model,
                api_key=model.api_key or _secret(model.api_key_env),
                base_url=model.base_url or _secret(model.base_url_env),
            )
        registry = ModelRegistry(models, registry.mock, registry.embedding_model)
        mock = os.getenv("NEUROROUTE_MOCK", "1" if registry.mock else "0") == "1"
        missing = {
            name
            for model in models.values()
            for name, value in (
                (model.api_key_env, model.api_key),
                (model.base_url_env, model.base_url),
            )
            if not value
        }
        if not mock and missing:
            names = ", ".join(sorted(missing))
            raise ConfigError(
                f"Set {names} in Streamlit Secrets or the environment to use Live mode."
            )
        settings = load_settings(ROOT / "config/settings.yaml")
        cache = ROOT / "data/cache/dashboard"
        if mock:
            cache /= "mock"
        base = Orchestrator(
            LLMClient(registry, DiskCache(cache / "neuroroute.sqlite3")),
            settings,
            retriever=_live_retriever(ROOT),
        )
        runtimes = {"neuroroute": base}
        for system in _BASELINES:
            runtimes[system] = replace(
                base, client=LLMClient(registry, DiskCache(cache / f"{system}.sqlite3"))
            )
        st.session_state["live_runtimes"] = (runtimes, mock)
    return st.session_state["live_runtimes"]


def _run_live(
    query: str, attachments: tuple[str, ...], systems: tuple[str, ...]
) -> tuple[dict[str, TraceView], dict[str, str], str]:
    from neuroroute.baselines import (
        run_always_large,
        run_always_small,
        run_fixed_pipeline,
    )
    from neuroroute.config import ConfigError

    baselines = dict(
        zip(
            _BASELINES,
            (run_always_small, run_always_large, run_fixed_pipeline),
            strict=True,
        )
    )
    try:
        runtimes, mock = _live_runtimes()
    except ConfigError as error:
        return {}, dict.fromkeys(systems, str(error)), "Live"
    views, errors = {}, {}
    for system in systems:
        runtime = runtimes[system]
        try:
            trace = (
                runtime.run_query(query, attachments)
                if system == "neuroroute"
                else baselines[system](query, attachments, runtime=runtime)
            )
            views[system] = from_trace(asdict(trace))
        except ConfigError as error:
            errors[system] = str(error)
        except (OSError, RuntimeError, ValueError) as error:
            errors[system] = f"The run ended with {type(error).__name__}."
    return views, errors, "Live · mock client" if mock else "Live"


def _preview(query: str) -> str:
    text = " ".join(query.split())
    return text if len(text) <= 90 else text[:89].rstrip() + "…"


def _matching_replay(
    query: str, selected: ReplayCase, candidates: list[ReplayCase]
) -> ReplayCase | None:
    key = " ".join(query.casefold().split())
    return next(
        (
            case
            for case in (selected, *candidates)
            if " ".join(case.query.casefold().split()) == key
        ),
        None,
    )


def _select_replay(index: int, query: str) -> None:
    st.session_state["saved-replay-query"] = index
    st.session_state[f"query-Replay-{index}"] = query


def _replay_presets(page: str, cases: list[ReplayCase]) -> None:
    presets = {
        case.scenario: index for index, case in enumerate(cases) if case.scenario
    }
    if page == "Compare":
        paired = presets.get("document")
        if (
            paired is not None
            and st.session_state.get("saved-replay-query", 0) != paired
        ):
            st.button(
                "Open four-system replay",
                on_click=_select_replay,
                args=(paired, cases[paired].query),
            )
        return
    available = [
        (presets[key], label, help_text)
        for key, label, help_text in _DEMO_SCENARIOS
        if key in presets
    ]
    if available:
        st.markdown("**Try a recorded run**")
        active = st.session_state.get("saved-replay-query", 0)
        for column, (index, label, help_text) in zip(
            st.columns(len(available)), available, strict=True
        ):
            column.button(
                label,
                help=help_text,
                width="stretch",
                type="primary" if index == active else "secondary",
                on_click=_select_replay,
                args=(index, cases[index].query),
            )


def _query_panel(
    mode: str, page: str, systems: tuple[str, ...]
) -> tuple[dict[str, TraceView], dict[str, str], str]:
    with st.container(border=True):
        if mode == "Replay":
            try:
                cases = _archive()
            except (OSError, TypeError, ValueError) as error:
                st.error(
                    f"The replay archive could not be opened ({type(error).__name__})."
                )
                return {}, {}, "Replay"
            if not cases:
                st.info(
                    "Saved traces become available here when the results directory contains a replay archive."
                )
                return {}, {}, "Replay"
            _replay_presets(page, cases)
            with st.expander("Browse saved queries"):
                saved = st.selectbox(
                    "Saved query",
                    range(len(cases)),
                    key="saved-replay-query",
                    format_func=lambda index: (
                        f"{_preview(cases[index].query)} · {cases[index].source}"
                    ),
                )
            selected = cases[saved]
        else:
            selected = None

        default = (
            selected.query
            if selected is not None
            else st.session_state.get(
                "last_live_query", "What is the capital of France?"
            )
        )
        query = st.text_area(
            "Query",
            value=default,
            height=80,
            key=f"query-{mode}-{saved if selected is not None else 'live'}",
        )
        if mode == "Live":
            controls, action = st.columns([3, 1.2], vertical_alignment="bottom")
            with controls, st.expander("Image or audio demo"):
                attachment = st.file_uploader(
                    "Image or audio file",
                    type=["jpg", "jpeg", "png", "webp", "wav", "mp3", "ogg", "m4a"],
                    key=f"attachment-{page}",
                )
                st.caption(
                    "modality routing decision only; no vision or audio model is attached"
                )
            with action:
                submitted = st.button(
                    "Compare query" if page == "Compare" else "Run query",
                    type="primary",
                    width="stretch",
                )
        else:
            attachment = None
            submitted = False

    if mode == "Replay" and selected is not None:
        match = _matching_replay(query, selected, cases)
        if match is None:
            st.info(
                "No saved run matches this query. Select a saved query or switch to Live."
            )
            return {}, {}, "Replay"
        st.caption(f"Replayed · {match.source}")
        return match.runs, {}, "Replayed"

    mime = (
        (guess_type(attachment.name)[0] or attachment.type)
        if attachment is not None
        else None
    )
    attachments = (mime,) if mime else ()
    key = (query.strip(), attachments, systems)
    state = st.session_state.setdefault("live_results", {})
    if submitted:
        if not key[0]:
            st.error("Enter a query to run.")
            return {}, {}, "Live"
        st.session_state["last_live_query"] = key[0]
        try:
            with st.spinner("Running the selected systems…"):
                state[page] = (key, _run_live(key[0], attachments, systems))
        except ImportError:
            st.error("Install requirements-full.txt to use Live mode.")
            return {}, {}, "Live"
        except (OSError, ValueError) as error:
            st.error(
                f"Live mode could not start ({type(error).__name__}). Check the local configuration."
            )
            return {}, {}, "Live"
    result = state.get(page)
    if result is not None and result[0] == key:
        return result[1]
    return {}, {}, "Live"


def _confidence_chart(trace: TraceView) -> None:
    points = [
        {"Attempt": str(index), "Confidence": attempt.confidence}
        for index, attempt in enumerate(trace.attempts, start=1)
        if attempt.confidence is not None
    ]
    if not points and trace.confidence is not None:
        points = [{"Attempt": "Final", "Confidence": trace.confidence}]
    if not points:
        st.caption("Confidence is unavailable for this run.")
        return
    chart = (
        alt.Chart(pd.DataFrame(points))
        .mark_line(
            point=alt.OverlayMarkDef(filled=True, size=75),
            color="#72E8BE",
            strokeWidth=2.6,
        )
        .encode(
            x=alt.X("Attempt:O", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y(
                "Confidence:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", title=None, tickCount=3),
            ),
            tooltip=["Attempt", alt.Tooltip("Confidence:Q", format=".1%")],
        )
        .properties(height=126)
    )
    st.altair_chart(chart, width="stretch")


def _human(value: str | None) -> str:
    return value.replace("_", " ").capitalize() if value else "—"


def _metric_list(values: tuple[tuple[str, str], ...]) -> None:
    rows = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
        for label, value in values
    )
    st.html(f'<dl class="nr-metrics">{rows}</dl>')


def _routing_details(trace: TraceView) -> None:
    estimate = trace.estimate
    if not estimate:
        return
    with st.expander("Routing decision"):
        for label, value in (
            ("Risk", _human(estimate.get("risk"))),
            ("Difficulty", percent(number(estimate.get("difficulty")))),
            ("Modality", _human(estimate.get("modality"))),
            (
                "Requested retrieval",
                {True: "Yes", False: "No"}.get(estimate.get("needs_retrieval"), "—"),
            ),
            (
                "Requested calculator",
                {True: "Yes", False: "No"}.get(estimate.get("needs_tool"), "—"),
            ),
            ("Estimator", _human(trace.estimator)),
            ("Predicted route", _human(estimate.get("route"))),
            ("Route confidence", percent(number(estimate.get("route_confidence")))),
        ):
            if value != "—":
                st.text(f"{label} · {value}")
        if rationale := estimate.get("rationale"):
            st.write(rationale)
        if trace.estimator_latency is not None or trace.estimator_cost is not None:
            st.caption(
                f"Estimator overhead · {seconds(trace.estimator_latency)} · {money(trace.estimator_cost)}"
            )


def _attempt_graph(attempt: AttemptView) -> None:
    if not attempt.nodes:
        st.caption("No execution nodes were recorded for this attempt.")
        return
    if not attempt.has_plan:
        st.caption(
            "The archive includes recorded nodes. Dependency edges are unavailable."
        )
    st.graphviz_chart(graph_dot(attempt), width="stretch")
    if len(attempt.nodes) >= 3:
        st.html(
            '<span class="nr-graph-hint">Scroll the graph to see every node.</span>'
        )
    names = {node.id: node.name for node in attempt.nodes}
    with st.expander("Node timings and dependencies", expanded=True):
        st.dataframe(
            [
                {
                    "Node": node.name,
                    "Depends on": ", ".join(
                        names.get(dep, dep) for dep in node.depends_on
                    )
                    or "—",
                    "Status": STATUS_NAMES.get(node.status, _human(node.status)),
                    "Latency": seconds(node.latency),
                    "Cost": money(node.cost),
                }
                for node in attempt.nodes
            ],
            hide_index=True,
            width="stretch",
        )
    evidence = [match for node in attempt.nodes for match in node.evidence]
    if evidence:
        with st.expander("Retrieved evidence"):
            for passage, score, source in evidence:
                st.caption(f"{source} · Similarity {percent(number(score))}")
                st.write(passage)
    outputs = [node for node in attempt.nodes if node.output and not node.evidence]
    if outputs:
        with st.expander("Node outputs"):
            for node in outputs:
                st.caption(node.name)
                st.write(node.output)
    if attempt.signals:
        signals = [
            f"{_human(name)} {percent(value)}"
            for name, value in attempt.signals.items()
            if value is not None
        ]
        if signals:
            st.caption("Confidence signals · " + " · ".join(signals))


def _provider_calls(trace: TraceView) -> None:
    if not trace.calls:
        return
    with st.expander("Recorded calls"):
        st.caption(
            "Cache hits show the original call measurements. Run totals count fresh tokens and cost."
        )
        st.dataframe(
            [
                {
                    "Node": _human(call.get("node")),
                    "Model": call.get("model", "—"),
                    "Input tokens": units(
                        number(call.get("prompt_tokens") or call.get("tokens_in"))
                    ),
                    "Output tokens": units(
                        number(call.get("completion_tokens") or call.get("tokens_out"))
                    ),
                    "Latency": seconds(number(call.get("latency_s"))),
                    "Cost": money(number(call.get("cost_usd"))),
                    "Status": STATUS_NAMES.get(
                        call.get("status"), _human(call.get("status"))
                    ),
                    "Cache hit": "Yes" if call.get("cached") else "No",
                    "Finish reason": _human(call.get("finish_reason")),
                    "Retries": units(number(call.get("retry_count"))),
                }
                for call in trace.calls
            ],
            hide_index=True,
            width="stretch",
        )


def _run_outcome(trace: TraceView) -> None:
    st.subheader("Final answer")
    st.write(trace.answer or "No answer was returned.")
    stop = _human(trace.stop_reason)
    st.caption(f"Stop reason · {stop}")
    if trace.correct is not None:
        st.caption(
            f"Saved benchmark score · {'Correct' if trace.correct else 'Incorrect'}"
        )
    if trace.gold_answer:
        st.text(f"Reference answer · {trace.gold_answer}")
    if trace.low_confidence:
        st.html('<span class="nr-pill warning">Low-confidence run</span>')
    if trace.answer_attempt is not None and len(trace.attempts) > 1:
        st.caption(f"Answer from attempt {trace.answer_attempt + 1}")
    _metric_list(
        (
            ("Confidence", percent(trace.confidence)),
            ("Wall time", seconds(trace.latency)),
            ("Run cost", money(trace.cost)),
            ("Tokens", units(trace.tokens)),
            ("Escalations", units(number(trace.escalation_count))),
        )
    )
    st.markdown("**Confidence by attempt**")
    _confidence_chart(trace)
    if trace.budget:
        with st.expander(
            "Run limits", expanded=trace.stop_reason in ("max_cost", "max_latency_s")
        ):
            _metric_list(
                (
                    (
                        "Latency limit",
                        seconds(number(trace.budget.get("max_latency_s"))),
                    ),
                    ("Cost limit", money(number(trace.budget.get("max_cost")))),
                    (
                        "Escalation limit",
                        units(number(trace.budget.get("max_escalations"))),
                    ),
                )
            )
            if trace.budget.get("budget_excludes_backoff"):
                st.caption("The latency limit excludes retry backoff.")


def _trace_detail(trace: TraceView, label: str, key: str) -> None:
    if not label.startswith("Replayed"):
        st.caption(label)
    graph, outcome = st.columns([2.25, 1])
    with graph, st.container(border=True, key="execution-graph"):
        st.subheader("Execution graph")
        if trace.attempts:
            choices = [
                "Initial plan",
                *(
                    f"Escalation {index} · {_human(attempt.rung)}"
                    for index, attempt in enumerate(trace.attempts[1:], start=1)
                ),
            ]
            selection = st.selectbox(
                "Execution attempt",
                range(len(choices)),
                format_func=choices.__getitem__,
                key=key,
            )
            attempt = trace.attempts[selection]
            if attempt.failure:
                st.caption(f"Failure signal · {_human(attempt.failure)}")
            _attempt_graph(attempt)
        _routing_details(trace)
        _provider_calls(trace)
    with outcome, st.container(border=True, key="run-outcome"):
        _run_outcome(trace)


def _compare(runs: dict[str, TraceView], errors: dict[str, str], mode: str) -> None:
    st.subheader("System comparison")
    st.caption(mode)
    for column, (system, label) in zip(
        st.columns(4), SYSTEM_NAMES.items(), strict=True
    ):
        with column, st.container(border=True, key=f"system-{system}"):
            st.markdown(f"**{label}**")
            trace = runs.get(system)
            if system in errors:
                st.error(errors[system])
            elif trace is None:
                st.caption("No saved run for this system.")
            else:
                st.caption(_route_summary(trace))
                st.write(trace.answer or "No answer was returned.")
    if runs:
        available = [system for system in SYSTEM_NAMES if system in runs]
        has_scores = any(trace.correct is not None for trace in runs.values())
        st.dataframe(
            [
                {
                    "System": SYSTEM_NAMES[system],
                    "Confidence": percent(runs[system].confidence),
                    "Latency": seconds(runs[system].latency),
                    "Cost": money(runs[system].cost),
                    "Tokens": units(runs[system].tokens),
                    "Escalations": units(number(runs[system].escalation_count)),
                    "Status": STATUS_NAMES.get(
                        runs[system].status, _human(runs[system].status)
                    ),
                    "Stop reason": _human(runs[system].stop_reason),
                    **(
                        {
                            "Saved score": {True: "Correct", False: "Incorrect"}.get(
                                runs[system].correct, "—"
                            )
                        }
                        if has_scores
                        else {}
                    ),
                }
                for system in available
            ],
            hide_index=True,
            width="stretch",
        )
        system = st.selectbox(
            "Inspect system",
            available,
            index=len(available) - 1,
            format_func=SYSTEM_NAMES.__getitem__,
        )
        _trace_detail(
            runs[system], f"{mode} · {SYSTEM_NAMES[system]}", "comparison-attempt"
        )


def _route_summary(trace: TraceView) -> str:
    if not trace.attempts or not trace.attempts[0].has_plan:
        return "Plan unavailable"
    nodes = trace.attempts[0].nodes
    route = [
        node.name
        for node in nodes
        if node.id in ("retriever", "calculator", "llm", "verifier", "asr", "vision")
    ]
    return " → ".join(route) or "Plan unavailable"


def _cost_at_scale(overall: list[dict[str, str]]) -> None:
    st.subheader("Cost at scale")
    costs = {row["system"]: number(row.get("average_cost_usd")) for row in overall}
    baselines = [name for name in _BASELINES if costs.get(name) is not None]
    adaptive = costs.get("neuroroute")
    if adaptive is None or not baselines:
        st.info(
            "Cost projections need measured averages for NeuroRoute and at least one baseline."
        )
        return
    baseline = st.selectbox(
        "Compare against",
        baselines,
        index=baselines.index("fixed_pipeline") if "fixed_pipeline" in baselines else 0,
        format_func=SYSTEM_NAMES.__getitem__,
    )
    measured = costs[baseline]
    st.caption(
        f"Measured per query · NeuroRoute {money(adaptive)} · {SYSTEM_NAMES[baseline]} {money(measured)}"
    )
    if measured is not None:
        st.dataframe(
            [
                {
                    "Queries": f"{count:,}",
                    SYSTEM_NAMES[baseline]: f"${fixed:,.2f}",
                    "NeuroRoute": f"${routed:,.2f}",
                    "Net savings": f"{savings:+,.2f} USD",
                }
                for count, fixed, routed, savings in project_costs(adaptive, measured)
            ],
            hide_index=True,
            width="stretch",
        )


def _benchmark_highlights(
    rows: list[dict[str, str]], accuracy_field: str, version: str, difficulty: str
) -> None:
    systems = {
        row["system"]: row for row in rows if row["difficulty_label"] == difficulty
    }
    fixed, adaptive = systems.get("fixed_pipeline", {}), systems.get("neuroroute", {})
    if not fixed or not adaptive:
        return
    st.caption(
        f"{version} · {difficulty.capitalize()} · NeuroRoute compared with the fixed pipeline"
    )
    for column, (label, field, format_value) in zip(
        st.columns(3),
        (
            ("Accuracy", accuracy_field, percent),
            ("Mean cost per query", "average_cost_usd", money),
            ("P95 latency", "p95_latency_s", seconds),
        ),
        strict=True,
    ):
        value, baseline = number(adaptive.get(field)), number(fixed.get(field))
        if value is None or baseline is None:
            continue
        delta = value - baseline
        if field == accuracy_field:
            difference = f"{delta * 100:+.1f} pp"
            better = delta >= 0
        elif field == "average_cost_usd" and baseline > 0:
            difference = f"{delta / baseline:+.1%}"
            better = delta <= 0
        else:
            difference = (
                f"{delta:+.2f} s" if field == "p95_latency_s" else f"{delta:+.6f} USD"
            )
            better = delta <= 0
        tone = "better" if better else "worse"
        with column:
            st.html(
                f'<div class="nr-kpi"><small>{label}</small><strong>{format_value(value)}</strong>'
                f'<span class="{tone}">{difference} vs fixed</span>'
                f"<span>Fixed pipeline {format_value(baseline)}</span></div>"
            )


def _benchmark_diagnostics(rows: list[dict[str, str]], difficulty: str) -> None:
    with st.expander("Run diagnostics"):
        st.dataframe(
            [
                {
                    "System": SYSTEM_NAMES.get(row["system"], row["system"]),
                    "Total tokens": units(number(row.get("total_tokens"))),
                    "Parse failures": percent(number(row.get("parse_failure_rate"))),
                    "API errors": percent(number(row.get("api_error_rate"))),
                    "Escalation rate": percent(number(row.get("escalation_rate"))),
                    "Estimator cost share": percent(
                        number(row.get("estimator_overhead_share"))
                    ),
                }
                for row in rows
                if row["difficulty_label"] == difficulty
            ],
            hide_index=True,
            width="stretch",
        )


def _results() -> None:
    try:
        evaluations = load_evaluations(RESULTS, ROOT / "config/settings.yaml")
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        st.error("The archived benchmark summaries or settings could not be opened.")
        return
    v1, v2 = evaluations.v1, evaluations.v2
    if not v1.rows or not v2.rows:
        st.info("The comparison needs both archived benchmark summaries.")
        return
    st.subheader("Measured performance")
    st.write(
        f"The evaluated NeuroRoute configuration used the **{evaluations.evaluated_estimator}** "
        f"estimator with the frozen **{evaluations.frozen_policy}** policy. "
        f"Live mode defaults to the **{evaluations.live_estimator}** estimator. "
        "Replay is the reference demo."
    )
    st.caption(f"{v1.version} · {v1.run_id}   |   {v2.version} · {v2.run_id}")
    reports = {report.version: report for report in (v2, v1)}
    filters, source = st.columns([1, 2])
    with filters:
        difficulty = st.selectbox(
            "Difficulty",
            sorted(
                {row["difficulty_label"] for row in (*v1.rows, *v2.rows)},
                key=lambda label: (label != "overall", label),
            ),
            format_func=str.capitalize,
        )
    with source:
        version = st.selectbox(
            "Chart and projection source",
            reports,
            format_func=lambda version: f"{version} · {reports[version].run_id}",
        )
    report = reports[version]
    _benchmark_highlights(report.rows, report.accuracy_field, version, difficulty)
    st.dataframe(
        evaluation_table(evaluations, difficulty), hide_index=True, width="stretch"
    )
    _benchmark_diagnostics(report.rows, difficulty)
    chart, costs = st.columns([1.6, 1])
    with chart, st.container(border=True):
        st.subheader("Benchmark charts")
        selected = st.selectbox("Chart", _CHARTS)
        path = report.directory / _CHARTS[selected]
        if path.is_file():
            st.image(str(path), width="stretch", caption=selected)
        else:
            st.info("This chart becomes available after running the analyzer.")
    with costs, st.container(border=True):
        st.caption(f"{version} · Overall test averages")
        _cost_at_scale(
            [row for row in report.rows if row["difficulty_label"] == "overall"]
        )


def main() -> None:
    st.set_page_config(
        page_title="NeuroRoute", layout="wide", initial_sidebar_state="auto"
    )
    st.markdown(_STYLES, unsafe_allow_html=True)
    with st.sidebar:
        st.html(
            '<div class="nr-brand"><i aria-hidden="true">N</i><span>NeuroRoute</span></div>'
        )
        page = st.radio("Workspace", tuple(_PAGE_DETAILS))
        mode = (
            st.radio("Mode", ("Replay", "Live"), horizontal=True)
            if page != "Results"
            else "Replay"
        )
        if page != "Results":
            st.caption(
                "Replay opens saved runs locally."
                if mode == "Replay"
                else "Live uses the configured provider and response cache."
            )

    _hero(page, mode)
    if page == "Results":
        _results()
        return
    systems = tuple(SYSTEM_NAMES) if page == "Compare" else ("neuroroute",)
    views, errors, label = _query_panel(mode, page, systems)
    if page == "Compare" and (views or errors):
        _compare(views, errors, label)
    elif errors.get("neuroroute"):
        st.error(errors["neuroroute"])
    elif "neuroroute" in views:
        _trace_detail(views["neuroroute"], f"{label} · NeuroRoute", "workbench-attempt")
    elif views:
        st.info(
            "A NeuroRoute trace is unavailable for this saved query. See Compare for its recorded baselines."
        )


if __name__ == "__main__":
    main()
