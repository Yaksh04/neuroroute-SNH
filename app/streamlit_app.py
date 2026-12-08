import os
from dataclasses import asdict, replace
from mimetypes import guess_type
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from app.trace_view import (
    STATUS_NAMES,
    SYSTEM_NAMES,
    ReplayCase,
    TraceView,
    from_trace,
    graph_dot,
    load_replays,
    money,
    number,
    percent,
    project_costs,
    read_summary,
    seconds,
)
from neuroroute.baselines import run_always_large, run_always_small, run_fixed_pipeline
from neuroroute.cache import DiskCache
from neuroroute.config import ConfigError, ModelRegistry, load_config
from neuroroute.llm import LLMClient
from neuroroute.orchestrator import Orchestrator
from neuroroute.planner import load_settings

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
_BASELINES = {
    "always_small": run_always_small,
    "always_large": run_always_large,
    "fixed_pipeline": run_fixed_pipeline,
}
_CHARTS = {
    "Cost vs accuracy": "cost_vs_accuracy.png",
    "Latency by difficulty": "latency_by_difficulty.png",
    "Confidence calibration": "calibration_reliability.png",
    "NeuroRoute stop reasons": "neuroroute_stop_reasons.png",
}
_PAGE_DETAILS = {
    "Workbench": (
        "Inference workbench",
        "Follow a query through its execution plan, confidence checks, and final answer.",
    ),
    "Compare": ("Compare systems", "Send one query through all four inference paths."),
    "Results": (
        "Benchmark results",
        "Review measured accuracy, latency, and cost across the test split.",
    ),
}
_STYLES = """
<style>
.block-container {max-width: 1440px; padding-top: 2.4rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] {border-right: 1px solid #28374d;}
.nr-brand {font-weight: 800; font-size: 1.12rem; letter-spacing: -.035em; color: #e8f0f8;}
.nr-brand span {color: #75e5c5;}
.nr-hero {display: flex; gap: 1.25rem; justify-content: space-between; align-items: center;
    padding: 1.7rem 2rem; border: 1px solid #2b4058; border-radius: 1.2rem;
    background: radial-gradient(ellipse at 100% 0%, #173b3c 0%, transparent 56%), #101b2c;
    margin-bottom: .75rem;}
.nr-hero h1 {font-size: clamp(2.05rem, 4vw, 3.6rem); letter-spacing: -.065em;
    line-height: 1.1; padding: 0; margin: .15rem 0 .65rem;}
.nr-hero p {margin: 0; color: #b8cae0; font-size: .98rem; max-width: 55ch;}
.nr-kicker {color: #75e5c5; text-transform: uppercase; letter-spacing: .17em;
    font-size: .73rem; font-weight: 750;}
.nr-mode {color: #a0f2db; background: #163534; border: 1px solid #32645e;
    padding: .42rem .85rem; border-radius: 3rem; white-space: nowrap;
    font-size: .8rem; font-weight: 700;}
.nr-metrics {background: #142238; border: 1px solid #2b4058; border-radius: .75rem;
    padding: .65rem .85rem; margin: 0;}
.nr-metrics div {display: flex; align-items: baseline; justify-content: space-between;
    gap: .6rem; padding: .25rem 0;}
.nr-metrics dt {color: #b8cae0;}
.nr-metrics dd {margin: 0; font-weight: 750; font-variant-numeric: tabular-nums;}
@media (max-width: 660px) {
    .block-container {padding: 2.1rem 1rem;}
    .nr-hero {padding: 1.2rem; align-items: flex-start; flex-direction: column; gap: .75rem;}
}
</style>
"""


@st.cache_data(ttl=60, show_spinner=False)
def _archive() -> list[ReplayCase]:
    return load_replays(RESULTS, ROOT / "data/benchmark.jsonl")


def _hero(page: str, mode: str) -> None:
    title, detail = _PAGE_DETAILS[page]
    label = "Saved benchmark" if page == "Results" else mode
    st.markdown(
        f'<header class="nr-hero"><div><div class="nr-kicker">NeuroRoute · SNH-AI-02</div>'
        f'<h1>{title}</h1><p>{detail}</p></div><div class="nr-mode">{label}</div></header>',
        unsafe_allow_html=True,
    )


def _secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return None
    return value if isinstance(value, str) and value.strip() else None


def _live_runtimes() -> tuple[dict[str, Orchestrator], bool]:
    if "live_runtimes" not in st.session_state:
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
        settings = load_settings(ROOT / "config/settings.yaml")
        cache = ROOT / "data/cache/dashboard"
        if mock:
            cache /= "mock"
        base = Orchestrator(
            LLMClient(registry, DiskCache(cache / "neuroroute.sqlite3")), settings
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
    runtimes, mock = _live_runtimes()
    views, errors = {}, {}
    for system in systems:
        runtime = runtimes[system]
        try:
            trace = (
                runtime.run_query(query, attachments)
                if system == "neuroroute"
                else _BASELINES[system](query, attachments, runtime=runtime)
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
            height=95,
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
                st.caption("Only the file type is passed to the demo node.")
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
        except (ConfigError, OSError, ValueError) as error:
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
        .mark_line(point=True, color="#75E5C5", strokeWidth=2.5)
        .encode(
            x=alt.X("Attempt:O", sort=None),
            y=alt.Y(
                "Confidence:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%"),
            ),
            tooltip=["Attempt", alt.Tooltip("Confidence:Q", format=".1%")],
        )
        .properties(height=155)
    )
    st.altair_chart(chart, width="stretch")


def _trace_detail(trace: TraceView, label: str, key: str) -> None:
    st.caption(label)
    graph, outcome = st.columns([2.05, 1])
    with graph, st.container(border=True):
        st.subheader("Execution graph")
        if trace.attempts:
            choices = [
                "Initial plan",
                *(
                    f"Escalation {index} · {(attempt.rung or 'new attempt').replace('_', ' ')}"
                    for index, attempt in enumerate(trace.attempts[1:], start=1)
                ),
            ]
            selection = st.selectbox(
                "Execution attempt",
                range(len(choices)),
                format_func=lambda index: choices[index],
                key=key,
            )
            attempt = trace.attempts[selection]
            if attempt.failure:
                st.caption(f"Failure signal · {attempt.failure.replace('_', ' ')}")
            if attempt.nodes:
                if not attempt.has_plan:
                    st.caption("Archived execution nodes")
                st.graphviz_chart(graph_dot(attempt), width="stretch")
                st.dataframe(
                    [
                        {
                            "Node": node.name,
                            "Status": STATUS_NAMES.get(node.status, node.status),
                            "Latency": seconds(node.latency),
                            "Cost": money(node.cost),
                        }
                        for node in attempt.nodes
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No execution nodes were recorded for this attempt.")
        if trace.estimator_latency is not None and trace.estimator_latency > 0:
            st.caption(
                f"Estimator overhead · {seconds(trace.estimator_latency)} · {money(trace.estimator_cost)}"
            )

    with outcome, st.container(border=True):
        st.subheader("Final answer")
        st.write(trace.answer or "No answer was returned.")
        st.caption(
            f"Stop reason · {(trace.stop_reason or 'unavailable').replace('_', ' ')}"
        )
        st.html(
            '<dl class="nr-metrics">'
            f"<div><dt>Confidence</dt><dd>{percent(trace.confidence)}</dd></div>"
            f"<div><dt>Latency</dt><dd>{seconds(trace.latency)}</dd></div>"
            f"<div><dt>Cost</dt><dd>{money(trace.cost)}</dd></div></dl>"
        )
        st.markdown("**Confidence by attempt**")
        _confidence_chart(trace)


def _compare(runs: dict[str, TraceView], errors: dict[str, str], mode: str) -> None:
    st.subheader("System comparison")
    st.caption(mode)
    for column, (system, label) in zip(
        st.columns(4), SYSTEM_NAMES.items(), strict=True
    ):
        with column, st.container(border=True):
            st.markdown(f"**{label}**")
            trace = runs.get(system)
            if system in errors:
                st.error(errors[system])
            elif trace is None:
                st.caption("No saved run for this system.")
            else:
                st.caption(
                    f"{seconds(trace.latency)} · {money(trace.cost)} · {percent(trace.confidence)} confidence"
                )
                st.write(trace.answer or "No answer was returned.")
    if runs:
        available = [system for system in SYSTEM_NAMES if system in runs]
        system = st.selectbox(
            "Inspect system",
            available,
            index=len(available) - 1,
            format_func=SYSTEM_NAMES.__getitem__,
        )
        _trace_detail(
            runs[system], f"{mode} · {SYSTEM_NAMES[system]}", "comparison-attempt"
        )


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


def _results() -> None:
    reports = {path.parent.name: path for path in sorted(RESULTS.glob("*/summary.csv"))}
    default = RESULTS / "summary.csv"
    if default.is_file():
        reports = {"Default summary": default, **reports}
    if not reports:
        st.info("Results appear here after the analyzer writes a benchmark summary.")
        return
    report = reports[st.selectbox("Benchmark report", reports)]
    try:
        rows = read_summary(report)
    except OSError:
        st.error("The benchmark summary could not be opened.")
        return
    if not rows:
        st.info("The selected benchmark summary contains no results.")
        return
    overall = [row for row in rows if row["difficulty_label"] == "overall"]
    has_rescore = any(row.get("rescored_accuracy") for row in rows)
    accuracy_label = "Original accuracy" if has_rescore else "Accuracy"
    st.subheader("Measured performance")
    difficulty = st.selectbox(
        "Difficulty",
        sorted(
            {row["difficulty_label"] for row in rows},
            key=lambda label: (label != "overall", label),
        ),
        format_func=str.capitalize,
    )
    st.dataframe(
        [
            {
                "System": SYSTEM_NAMES.get(row["system"], row["system"]),
                "Items": row["count"],
                accuracy_label: percent(number(row.get("accuracy"))),
                **(
                    {"Rescored accuracy": percent(number(row.get("rescored_accuracy")))}
                    if has_rescore
                    else {}
                ),
                "Mean latency": seconds(number(row.get("average_latency_s"))),
                "P95 latency": seconds(number(row.get("p95_latency_s"))),
                "Mean cost": money(number(row.get("average_cost_usd"))),
            }
            for row in rows
            if row["difficulty_label"] == difficulty
        ],
        hide_index=True,
        width="stretch",
    )
    chart, costs = st.columns([1.6, 1])
    with chart, st.container(border=True):
        st.subheader("Benchmark charts")
        selected = st.selectbox("Chart", _CHARTS)
        path = report.parent / _CHARTS[selected]
        if path.is_file():
            st.image(str(path), width="stretch", caption=selected)
        else:
            st.info("This chart becomes available after running the analyzer.")
    with costs, st.container(border=True):
        _cost_at_scale(overall)


def main() -> None:
    st.set_page_config(
        page_title="NeuroRoute", layout="wide", initial_sidebar_state="expanded"
    )
    st.markdown(_STYLES, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            '<div class="nr-brand"><span>Neuro</span>Route</div>',
            unsafe_allow_html=True,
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
