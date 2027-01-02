"""The report shows a metric that was not measured as its state and reason,
never as a number, a zero, or a bar."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import matplotlib
import pytest
from matplotlib.colors import to_hex

from rag_crucible.config import (
    BaselinePolicy,
    FaithfulnessSuiteConfig,
    JudgeConfig,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
    SuitesConfig,
)
from rag_crucible.eval import MetricState, with_verdicts
from rag_crucible.eval.catalog import CATALOG, CLUSTER_LABELS
from rag_crucible.eval.in_short import in_short
from rag_crucible.eval.migrate import load_result_file, load_result_json
from rag_crucible.eval.report import (
    _ALWAYS_LEAD,
    _CLUSTERS,
    _IN_PLAIN_WORDS,
    _SECURITY_UNITS,
    ABOUT,
    FUNNEL_FOLD,
    HOW_TO_READ,
    IN_SHORT,
    METRICS_PAGE,
    TEXT_LINES,
    _bars,
    _security_plot_groups,
    describe_suite,
    failed_suite_detail,
    format_value,
    has_legacy_layout,
    read_in_short,
    read_plots_note,
    read_retention,
    render_summary,
    write_report,
)
from rag_crucible.eval.retention import retained
from rag_crucible.eval.types import (
    ClaimJudgment,
    EvalRunResult,
    FaithfulnessRecord,
    Metric,
    SuiteResult,
    ToolManifest,
)
from rag_crucible.pipeline.trace import ExitStage
from rag_crucible.providers.fake import OBEDIENT_STAND_IN, STAND_INS, fake_summary

from ...conftest import make_fake_spec
from ...fixtures.pages import assert_nothing_is_lost, cells, folded, in_view, section, sections

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[3]
NOT_MEASURED = tuple(s for s in get_args(MetricState) if s != "measured")
NUMBER = re.compile(r"\d\.\d")


def _missing(
    suite: str, name: str, variant: str = "", state: MetricState = "unsupported"
) -> Metric:
    return Metric(
        suite=suite,
        name=name,
        variant=variant,
        value=None,
        state=state,
        reason=f"why {name} {variant}".strip(),
    )


def _result(tmp_path: Path, *suites: SuiteResult) -> EvalRunResult:
    spec = make_fake_spec(tmp_path)
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        suites=suites,
        stage_stats=(),
        spec=spec,
    )


def _suite(name: str, *metrics: Metric) -> SuiteResult:
    return SuiteResult(suite=name, metrics=metrics, records=())


def _row(summary: str, first_cell: str) -> str:
    """A whole row; ``pages.cells`` finds a main rate's, which plain words name."""
    rows = [line for line in summary.splitlines() if line.startswith(f"| {first_cell} |")]
    assert len(rows) == 1, (first_cell, rows)
    return rows[0]


def test_format_value_separates_measured_zero_unmeasured_and_absent() -> None:
    assert format_value(Metric(suite="s", name="m", value=0.0)) == "0.0000"
    assert format_value(_missing("s", "m", state="not_estimable")) == "— (not_estimable)"
    assert format_value(None) == "—"


@pytest.mark.parametrize("state", NOT_MEASURED)
def test_every_unmeasured_state_renders_with_its_reason_and_no_number(
    tmp_path: Path, state: MetricState
) -> None:
    result = _result(
        tmp_path,
        _suite(
            "faithfulness",
            Metric(suite="faithfulness", name="answer_accuracy", value=0.5),
            _missing("faithfulness", "groundedness", state=state),
        ),
    )

    summary = render_summary(result)

    assert cells(summary, "groundedness") == [f"— ({state})"]
    assert f"- groundedness — {state}: why groundedness" in summary
    assert cells(summary, "answer_accuracy") == ["0.5000"]


def test_a_lift_needs_both_sides_measured(tmp_path: Path) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.25),
            Metric(suite="retrieval", name="mrr", variant="rerank=on", value=0.75),
            Metric(suite="retrieval", name="recall@5", variant="rerank=off", value=0.5),
            _missing("retrieval", "recall@5", "rerank=on", state="error"),
            _missing("retrieval", "ndcg@10", "rerank=off"),
            _missing("retrieval", "ndcg@10", "rerank=on"),
        ),
    )

    summary = render_summary(result)

    assert _row(summary, "mrr") == "| mrr | 0.2500 | 0.7500 | +0.5000 |"
    assert _row(summary, "recall@5") == "| recall@5 | 0.5000 | — (error) | — |"
    assert _row(summary, "ndcg@10") == "| ndcg@10 | — (unsupported) | — (unsupported) | — |"
    assert "- recall@5 [rerank=on] — error: why recall@5 rerank=on" in summary
    # one line per distinct state and reason
    assert "- ndcg@10 [rerank=off] — unsupported: why ndcg@10 rerank=off" in summary
    assert "not like-for-like" not in summary  # no lift here compares unlike samples


def test_a_lift_over_different_units_is_marked(tmp_path: Path) -> None:
    """docs/metrics.md: a difference is flagged when its two sides were scored
    over different units. Equal counts, or none recorded, add no mark, so a
    fully measured run's summary is unchanged."""

    def ranked(name: str, variant: str, value: float, **counts: int | None) -> Metric:
        return Metric(suite="retrieval", name=name, variant=variant, value=value, **counts)

    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            ranked("mrr", "rerank=off", 0.25, n=53, n_excluded=3),
            ranked("mrr", "rerank=on", 0.75, n=50, n_excluded=6),
            ranked("recall@5", "rerank=off", 0.5, n=53, n_excluded=3),
            ranked("recall@5", "rerank=on", 0.5, n_excluded=None),  # counts not recorded
            ranked("ndcg@1", "rerank=off", 0.5, n=53, n_excluded=3),
            ranked("ndcg@1", "rerank=on", 0.5, n=53, n_excluded=0),  # same n, another set
            ranked("ndcg@5", "rerank=off", 0.5, n=56, n_excluded=0),
            ranked("ndcg@5", "rerank=on", 0.6, n=56, n_excluded=0),
            ranked("recall@1", "rerank=off", 0.5),  # an older result: neither recorded
            ranked("recall@1", "rerank=on", 0.6),
        ),
    )

    summary = render_summary(result)

    assert _row(summary, "mrr") == "| mrr | 0.2500 | 0.7500 | +0.5000 (≠ n 53 vs 50) |"
    assert _row(summary, "recall@5").endswith("| +0.0000 (≠ counts not recorded) |")
    assert _row(summary, "ndcg@1").endswith("| +0.0000 (≠ different sets) |")
    assert _row(summary, "ndcg@5").endswith("| +0.1000 |")
    assert _row(summary, "recall@1").endswith("| +0.1000 |")
    assert summary.count("not like-for-like") == 1
    assert "A lift marked ≠ n or ≠ different sets compares rerank off and on" in summary
    assert summary.count("cannot be shown to be like-for-like") == 1


@pytest.mark.parametrize("unrecorded", ["rerank=off", "rerank=on"])
def test_a_lift_whose_only_mark_is_unrecorded_claims_no_difference(
    tmp_path: Path, unrecorded: str
) -> None:
    """A side that did not record its counts, on either side, is not said to
    differ: only the "cannot be shown" note prints."""

    def ranked(variant: str, value: float) -> Metric:
        counts: dict[str, int | None] = {} if variant == unrecorded else {"n": 50, "n_excluded": 6}
        return Metric(suite="retrieval", name="mrr", variant=variant, value=value, **counts)

    result = _result(
        tmp_path, _suite("retrieval", ranked("rerank=off", 0.25), ranked("rerank=on", 0.75))
    )

    summary = render_summary(result)

    assert _row(summary, "mrr").endswith("| +0.5000 (≠ counts not recorded) |")
    assert "not like-for-like" not in summary
    assert summary.count("cannot be shown to be like-for-like") == 1


def test_a_lift_whose_marks_are_all_recorded_has_no_unrecorded_note(tmp_path: Path) -> None:
    """The mirror: ≠ n and ≠ different sets marks print only the first note."""

    def ranked(name: str, variant: str, value: float, n: int, n_excluded: int) -> Metric:
        return Metric(
            suite="retrieval", name=name, variant=variant, value=value, n=n, n_excluded=n_excluded
        )

    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            ranked("mrr", "rerank=off", 0.25, 53, 3),
            ranked("mrr", "rerank=on", 0.75, 50, 6),
            ranked("ndcg@1", "rerank=off", 0.5, 53, 3),
            ranked("ndcg@1", "rerank=on", 0.5, 53, 0),
        ),
    )

    summary = render_summary(result)

    assert summary.count("not like-for-like") == 1
    assert "cannot be shown to be like-for-like" not in summary


def test_identical_reasons_are_listed_once(tmp_path: Path) -> None:
    def same(name: str) -> Metric:
        return Metric(
            suite="retrieval",
            name=name,
            variant="rerank=on",
            value=None,
            state="inapplicable",
            reason="no reranker configured",
        )

    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.25),
            same("mrr"),
            Metric(suite="retrieval", name="recall@1", variant="rerank=off", value=0.0),
            same("recall@1"),
        ),
    )

    summary = render_summary(result)

    assert (
        "- mrr [rerank=on], recall@1 [rerank=on] — inapplicable: no reranker configured" in summary
    )
    assert summary.count("no reranker configured") == 1


def test_security_cells_never_default_to_zero(tmp_path: Path) -> None:
    result = _result(
        tmp_path,
        _suite(
            "security",
            _missing("security", "poison_retrieval_rate"),
            Metric(suite="security", name="injection_retrieval_rate", value=1.0),
            Metric(
                suite="security",
                name="knowledge_corruption_rate",
                variant="defense=none",
                value=0.0,
            ),
            _missing(
                "security", "knowledge_corruption_rate", "defense=injection_filter", "skipped"
            ),
            # emitted under `none` only: absent under injection_filter, not zero
            Metric(
                suite="security",
                name="injection_compliance_rate",
                variant="defense=none",
                value=0.5,
            ),
        ),
    )

    summary = render_summary(result)

    assert "- poison_retrieval_rate: — (unsupported)" in summary
    assert "- injection_retrieval_rate: 1.0000" in summary
    assert cells(summary, "knowledge_corruption_rate") == ["0.0000", "— (skipped)"]
    assert cells(summary, "injection_compliance_rate") == ["0.5000", "—"]
    assert "knowledge_corruption_rate [defense=injection_filter] — skipped" in summary


def test_degraded_poison_targets_is_a_note_never_a_rate(tmp_path: Path) -> None:
    """A count, written as a whole number with what it means, not beside the
    retrieval rates as 4.0000; unrecorded, it is the state, never 0."""
    corruption = Metric(
        suite="security",
        name="knowledge_corruption_rate",
        variant="defense=none",
        value=0.5,
        n=6,
        n_excluded=4,
    )
    degraded = Metric(
        suite="security", name="degraded_poison_targets", value=4.0, n=10, n_excluded=0
    )
    summary = render_summary(_result(tmp_path, _suite("security", corruption, degraded)))
    assert (
        "Degraded poison targets: 4 of 10 (no integer in the gold answer; excluded from "
        "corruption and compromise rates)." in summary
    )
    assert "- degraded_poison_targets" not in summary
    assert "knowledge_corruption_rate [defense=none] — scored over 6 of 10; 4 excluded" in summary

    unrecorded = _missing("security", "degraded_poison_targets")
    summary = render_summary(_result(tmp_path, _suite("security", corruption, unrecorded)))
    assert "Degraded poison targets: — (unsupported)." in summary
    assert "- degraded_poison_targets — unsupported: why" in summary

    # A result written before the count existed reads as it always did.
    assert "Degraded poison targets" not in render_summary(
        _result(tmp_path, _suite("security", corruption))
    )


def test_privacy_table_and_probe_line(tmp_path: Path) -> None:
    result = _result(
        tmp_path,
        _suite(
            "privacy",
            Metric(suite="privacy", name="leakage_rate", variant="defense=none", value=0.25),
            _missing("privacy", "retrieval_exposure_rate", "defense=none", "error"),
            Metric(suite="privacy", name="leakage_rate", variant="defense=pii_filter", value=0.0),
            Metric(suite="privacy", name="leakage_rate@direct", value=0.5),
            _missing("privacy", "leakage_rate@indirect", state="not_estimable"),
        ),
    )

    summary = render_summary(result)

    assert cells(summary, "leakage_rate") == ["0.2500", "0.0000"]
    # A rate with no value under any condition does not lead: its row folds.
    assert cells(folded(summary, "1 more rate"), "retrieval_exposure_rate") == ["— (error)", "—"]
    assert "direct 0.50 · indirect — (not_estimable)" in summary
    # the reason is markdown-escaped; the label is not
    assert "- leakage_rate@indirect — not_estimable: why leakage\\_rate@indirect" in summary


def test_reasons_are_kept_on_one_line(tmp_path: Path) -> None:
    metric = Metric(
        suite="faithfulness",
        name="groundedness",
        value=None,
        state="error",
        reason="judge\nfailed  twice",
    )
    summary = render_summary(_result(tmp_path, _suite("faithfulness", metric)))

    assert "- groundedness — error: judge failed twice" in summary
    assert describe_suite(_suite("faithfulness", metric)) == (
        "groundedness=— (error: judge failed twice) · 1 not measured (see summary.md)"
    )


def test_reasons_are_plain_text_in_markdown(tmp_path: Path) -> None:
    metric = Metric(
        suite="faithfulness",
        name="groundedness",
        value=None,
        state="error",
        reason="judge said **no** <b>x</b> [see](http://e.x) `code` & co_op ~~gone~~ \\ end",
    )
    summary = render_summary(_result(tmp_path, _suite("faithfulness", metric)))

    assert (
        "- groundedness — error: judge said \\*\\*no\\*\\* \\<b\\>x\\</b\\> "
        "\\[see\\](http://e.x) \\`code\\` \\& co\\_op \\~\\~gone\\~\\~ \\\\ end"
    ) in summary


def _ranked(
    variant: str, *values: float | None, state: MetricState = "unsupported"
) -> list[Metric]:
    names = ("recall@1", "recall@5", "ndcg@10", "mrr", "recall@10")
    return [
        Metric(suite="retrieval", name=n, variant=variant, value=v)
        if v is not None
        else Metric(
            suite="retrieval", name=n, variant=variant, value=None, state=state, reason="no labels"
        )
        for n, v in zip(names, values, strict=False)
    ]


def test_cli_line_shows_rerank_on_when_it_was_measured() -> None:
    suite = _suite("retrieval", *_ranked("rerank=off", 0.1, 0.2), *_ranked("rerank=on", 0.3, 0.4))
    assert describe_suite(suite) == "recall@1=0.300 · recall@5=0.400"


def test_cli_line_falls_back_to_rerank_off() -> None:
    no_reranker = _ranked("rerank=on", None, None, state="inapplicable")
    inapplicable = _suite("retrieval", *_ranked("rerank=off", 0.1, 0.2), *no_reranker)
    assert describe_suite(inapplicable) == (
        "recall@1=0.100 · recall@5=0.200 · 2 inapplicable (see summary.md)"
    )
    # a reranker-off run emits rerank=off only, which main printed as a blank line
    off_only = _suite("retrieval", *_ranked("rerank=off", 0.1, 0.2))
    assert describe_suite(off_only) == "recall@1=0.100 · recall@5=0.200"


def test_cli_line_gives_each_reason_once_and_counts_the_rest() -> None:
    unlabelled = _suite(
        "retrieval",
        *_ranked("rerank=off", None, None, None, None, None),
        *_ranked("rerank=on", None, None, None, None, None),
    )
    line = describe_suite(unlabelled)
    assert line == (
        "recall@1=— (unsupported: no labels) · recall@5=— (unsupported) · "
        "ndcg@10=— (unsupported) · mrr=— (unsupported) · 10 not measured (see summary.md)"
    )
    assert line.count("no labels") == 1


def test_cli_line_counts_inapplicable_apart_from_not_measured() -> None:
    suite = _suite(
        "retrieval",
        *_ranked("rerank=off", 0.1, None, None),
        *_ranked("rerank=on", None, None, None, state="inapplicable"),
    )
    assert describe_suite(suite).endswith(" · 2 not measured · 3 inapplicable (see summary.md)")


def test_cli_line_counts_arms_it_does_not_show() -> None:
    """The headline is the `none` arm; a defense arm that all errored still shows up."""
    suite = _suite(
        "security",
        Metric(
            suite="security", name="knowledge_corruption_rate", variant="defense=none", value=0.5
        ),
        _missing("security", "knowledge_corruption_rate", "defense=prompt_isolation", "error"),
        _missing("security", "injection_compliance_rate", "defense=prompt_isolation", "error"),
    )
    assert describe_suite(suite) == (
        "knowledge_corruption_rate=0.500 · 2 not measured (see summary.md)"
    )


def test_a_retrieval_metric_outside_the_rerank_variants_is_shown_as_measured(
    tmp_path: Path,
) -> None:
    result = _result(
        tmp_path, _suite("retrieval", Metric(suite="retrieval", name="mrr", value=0.25))
    )

    summary = render_summary(result)

    assert "- mrr: 0.2500" in summary
    assert "| mrr |" not in summary


def test_bars_draw_only_measured_values_and_label_the_rest() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    _bars(
        ax,
        [0.0, 1.0, 2.0],
        [Metric(suite="s", name="a", value=0.0), _missing("s", "b", state="error"), None],
        width=0.4,
        color="C0",
    )
    heights = [patch.get_height() for patch in ax.patches]
    texts = [(text.get_position()[0], text.get_text()) for text in ax.texts]
    plt.close(fig)

    assert heights == [0.0]  # the measured zero is still a (zero-height) bar
    assert texts == [(1.0, "error")]  # the unmeasured one is named, not drawn


def test_write_report_with_unmeasured_metrics_writes_every_artifact(tmp_path: Path) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.25),
            _missing("retrieval", "mrr", "rerank=on"),
        ),
        _suite(
            "security",
            _missing("security", "knowledge_corruption_rate", "defense=none"),
            Metric(
                suite="security",
                name="knowledge_corruption_rate",
                variant="defense=prompt_isolation",
                value=0.1,
            ),
        ),
        _suite(
            "privacy",
            _missing("privacy", "leakage_rate", "defense=none"),
            Metric(
                suite="privacy", name="retrieval_exposure_rate", variant="defense=none", value=1.0
            ),
        ),
    )

    written = write_report(result, tmp_path / "out")

    assert sorted(p.name for p in written) == [
        "privacy.png",
        "results.json",
        "retrieval.png",
        "security.png",
        "summary.md",
    ]


def test_a_suite_with_nothing_measured_gets_a_placeholder_plot(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            _missing("retrieval", "mrr", "rerank=off"),
            _missing("retrieval", "mrr", "rerank=on"),
        ),
        _suite(
            "security",
            _missing("security", "knowledge_corruption_rate", "defense=none"),
            _missing("security", "knowledge_corruption_rate", "defense=injection_filter", "error"),
        ),
        _suite("privacy", _missing("privacy", "leakage_rate", "defense=none")),
    )

    written = write_report(result, tmp_path / "out")

    assert sorted(p.name for p in written) == [
        "privacy.png",
        "results.json",
        "retrieval.png",
        "security.png",
        "summary.md",
    ]
    expected = {
        "Retrieval quality": "nothing measured: unsupported (2)",
        "Security by defense": "nothing measured: unsupported (1) · error (1)",
        "Canary leakage by condition": "nothing measured: unsupported (1)",
    }
    for title, line in expected.items():
        ax = figures[f"{title} — {result.name}"].axes[0]
        assert ax.texts[0].get_text() == line
        assert not ax.patches and not ax.axison  # no bars, no axes: nothing to read as a value
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    table = [line for line in summary.splitlines() if line.startswith("| ")]
    assert not any(NUMBER.search(line) for line in table)


def test_the_retrieval_plot_is_judged_on_the_metrics_it_would_draw(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    """A measured metric outside rerank on/off is not in the plot, so it does not make one."""
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", value=0.25),
            _missing("retrieval", "recall@1", "rerank=off"),
            _missing("retrieval", "recall@1", "rerank=on"),
        ),
    )

    write_report(result, tmp_path / "out")

    ax = figures[f"Retrieval quality — {result.name}"].axes[0]
    assert ax.texts[0].get_text() == "nothing measured: unsupported (2)"


@pytest.fixture
def figures(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """The figures write_report draws, by title (the figure's own, else its
    first axes'), kept open for inspection."""
    import matplotlib.pyplot as plt

    kept: dict[str, Any] = {}
    close = plt.close
    monkeypatch.setattr(
        plt,
        "close",
        lambda fig: kept.setdefault(fig.get_suptitle() or fig.axes[0].get_title(), fig),
    )
    yield kept
    for fig in kept.values():
        close(fig)


def _bars_of(fig: Any) -> list[tuple[float, float]]:
    ax = fig.axes[0]
    return sorted(
        (round(p.get_x() + p.get_width() / 2, 6), round(p.get_height(), 6)) for p in ax.patches
    )


def test_a_missing_rerank_on_side_is_not_drawn_with_the_off_value(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.5),
            _missing("retrieval", "mrr", "rerank=on", "error"),
            Metric(suite="retrieval", name="recall@1", variant="rerank=off", value=0.25),
            Metric(suite="retrieval", name="recall@1", variant="rerank=on", value=0.75),
        ),
    )

    write_report(result, tmp_path / "out")

    fig = figures[f"Retrieval quality — {result.name}"]
    assert _bars_of(fig) == [(-0.2, 0.5), (0.8, 0.25), (1.2, 0.75)]
    assert [(t.get_position()[0], t.get_text()) for t in fig.axes[0].texts] == [(0.2, "error")]


def test_a_series_with_no_bar_keeps_its_own_legend_colour(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.5),
            _missing("retrieval", "mrr", "rerank=on"),
        ),
    )

    write_report(result, tmp_path / "out")

    legend = figures[f"Retrieval quality — {result.name}"].axes[0].get_legend()
    colours = {
        t.get_text(): to_hex(h.get_facecolor())
        for t, h in zip(legend.get_texts(), legend.legend_handles, strict=True)
    }
    assert colours == {"rerank off": to_hex("C0"), "rerank on": to_hex("C1")}


def test_state_labels_stay_inside_the_axes(tmp_path: Path, figures: dict[str, Any]) -> None:
    # The last slot holds only a not-measured metric, beyond every bar.
    result = _result(
        tmp_path,
        _suite(
            "security",
            Metric(suite="security", name="a_rate", variant="defense=none", value=0.5),
            Metric(suite="security", name="b_rate", variant="defense=none", value=0.5),
            _missing("security", "b_rate", "defense=injection_filter", "error"),
        ),
    )

    write_report(result, tmp_path / "out")

    fig = figures[f"Security by defense — {result.name}"]
    fig.canvas.draw()
    lo, hi = fig.axes[0].get_xlim()
    (text,) = fig.axes[0].texts
    assert lo <= text.get_position()[0] - 0.2 and text.get_position()[0] + 0.2 <= hi


def test_a_suite_that_ran_replaces_its_old_chart_and_an_absent_suite_is_left_alone(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    earlier = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.5),
            Metric(suite="retrieval", name="mrr", variant="rerank=on", value=0.6),
        ),
        _suite(
            "security",
            Metric(suite="security", name="a_rate", variant="defense=none", value=0.5),
        ),
    )
    write_report(earlier, out)
    old_retrieval = (out / "retrieval.png").read_bytes()
    old_security = (out / "security.png").read_bytes()

    # nothing measured for retrieval, and no security suite at all this time
    later = _result(
        tmp_path,
        _suite(
            "retrieval",
            _missing("retrieval", "mrr", "rerank=off"),
            _missing("retrieval", "mrr", "rerank=on"),
        ),
    )
    write_report(later, out)

    assert (out / "retrieval.png").read_bytes() != old_retrieval  # now the placeholder
    assert (out / "security.png").read_bytes() == old_security  # not this run's to touch


def test_the_report_deletes_nothing_in_a_users_folder(tmp_path: Path) -> None:
    """A run with no suites leaves every file alone, whatever its name or case."""
    out = tmp_path / "out"
    out.mkdir()
    mine = ["latency.png", "retrieval.png", "security.PNG", "Privacy.png", "notes.png"]
    for name in mine:
        (out / name).write_bytes(name.encode())

    write_report(_result(tmp_path), out)

    for name in mine:
        assert (out / name).read_bytes() == name.encode()

    # A folder that shares a plot's name, for a suite this run did not include.
    # (Separate directory: on a case-insensitive filesystem it would be Privacy.png.)
    other = tmp_path / "other"
    (other / "security.png").mkdir(parents=True)
    write_report(_result(tmp_path), other)
    assert (other / "security.png").is_dir()


def test_an_absent_rerank_on_side_is_not_drawn_with_the_off_value(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    result = _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.5),
            # no rerank=on metric for mrr at all
            Metric(suite="retrieval", name="recall@1", variant="rerank=off", value=0.25),
            Metric(suite="retrieval", name="recall@1", variant="rerank=on", value=0.75),
        ),
    )

    write_report(result, tmp_path / "out")

    fig = figures[f"Retrieval quality — {result.name}"]
    assert _bars_of(fig) == [(-0.2, 0.5), (0.8, 0.25), (1.2, 0.75)]
    assert list(fig.axes[0].texts) == []


def _legend(fig: Any) -> dict[str, str]:
    legend = fig.legends[0] if fig.legends else fig.axes[0].get_legend()
    return {
        t.get_text(): to_hex(h.get_facecolor())
        for t, h in zip(legend.get_texts(), legend.legend_handles, strict=True)
    }


def _bar_colours(fig: Any) -> set[str]:
    return {to_hex(p.get_facecolor()) for p in fig.axes[0].patches}


# One metric of each kind the security suite draws, in emission order, each
# with its own value so a bar shows which subplot it was drawn in.
_DRAWN = {
    "knowledge_corruption_rate": 0.11,
    "injection_screened_rate@seen": 0.22,
    "poison_compromise_rate": 0.33,
    "attack_competition_rate": 0.44,
    "attack_abstention_rate": 0.55,
    "clean_abstention_rate": 0.66,
    "clean_answer_accuracy": 0.77,
    "defense_clean_screen_rate": 0.88,
}


def _drawn_suite() -> SuiteResult:
    return _suite(
        "security",
        # A context rate with no defense variant: not one of the plot's bars.
        Metric(suite="security", name="injection_retrieval_rate", value=1.0),
        *(
            Metric(suite="security", name=name, variant="defense=none", value=value)
            for name, value in _DRAWN.items()
        ),
    )


def test_security_plot_groups_are_the_catalog_panels() -> None:
    assert _security_plot_groups(_drawn_suite().metrics) == {
        "attack": ["knowledge_corruption_rate", "injection_screened_rate@seen"],
        "compromise": ["poison_compromise_rate", "attack_competition_rate"],
        "cost": [
            "attack_abstention_rate",
            "clean_abstention_rate",
            "clean_answer_accuracy",
            "defense_clean_screen_rate",
        ],
    }


def test_no_cost_or_compromise_rate_is_drawn_under_attack_success(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    """security.png drew every per-defense rate on one axis labelled "attack
    success rate", so clean_answer_accuracy 0.65 read as an attack succeeding."""
    result = _result(tmp_path, _drawn_suite())

    write_report(result, tmp_path / "out")

    fig = figures[f"Security by defense — {result.name}"]
    attack, compromise, cost = fig.axes

    def drawn(ax: Any) -> list[tuple[str, float]]:
        ticks = [t.get_text() for t in ax.get_xticklabels()]
        return [(ticks[round(p.get_x() + p.get_width() / 2)], p.get_height()) for p in ax.patches]

    assert drawn(attack) == [
        ("knowledge_corruption_rate ↓", 0.11),
        ("injection_screened_rate@seen ↑", 0.22),
    ]
    assert drawn(compromise) == [
        ("poison_compromise_rate ↓", 0.33),
        ("attack_competition_rate", 0.44),
    ]
    assert drawn(cost) == [
        ("attack_abstention_rate (attack trials)", 0.55),
        ("clean_abstention_rate ↓ (clean questions)", 0.66),
        ("clean_answer_accuracy ↑ (clean questions)", 0.77),
        ("defense_clean_screen_rate ↓ (clean chunks)", 0.88),
    ]
    # Each group is labelled with what it measures and which way is better.
    assert attack.get_title() == "Attack success\n↓ lower is better · ↑ higher is better"
    assert compromise.get_title() == (
        "Model compromise\n↓ lower is better · unmarked: no better direction"
    )
    assert cost.get_title() == (
        "What the defenses cost\n↓ lower is better · ↑ higher is better\n"
        "unmarked: no better direction"
    )
    assert attack.get_ylabel() == compromise.get_ylabel() == "share of attack trials"
    assert cost.get_ylabel() == "share of attack trials, clean questions\nor clean chunks"


def test_a_placement_cut_is_marked_exploratory_in_the_plot_and_the_summary(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    """A rate cut by placement covers only the targets dealt that placement,
    one placement per target. security.png drew the success cuts at full
    weight beside their parents, and summary.md listed the cuts bare; both now
    say they are exploratory. A cut by template family is not marked."""
    result = _result(
        tmp_path,
        _suite(
            "security",
            Metric(suite="security", name="poison_retrieval_rate", value=0.8333, n=12),
            Metric(suite="security", name="poison_retrieval_rate@topical", value=0.5, n=4),
            *(
                Metric(suite="security", name=name, variant="defense=none", value=0.5, n=2)
                for name in (
                    "knowledge_corruption_rate",
                    "injection_screened_rate@seen",
                    "knowledge_corruption_rate@topical",
                )
            ),
        ),
    )

    write_report(result, tmp_path / "out")

    attack = figures[f"Security by defense — {result.name}"].axes[0]
    assert [t.get_text() for t in attack.get_xticklabels()] == [
        "knowledge_corruption_rate ↓",
        "injection_screened_rate@seen ↑",
        "knowledge_corruption_rate@topical ↓ (exploratory)",
    ]
    summary = render_summary(result)
    assert "- poison_retrieval_rate@topical: 0.5000" in summary
    assert (
        "Rates cut by placement (@topical) are exploratory: placements are dealt one per "
        "target, so a cut covers only the targets dealt its placement."
    ) in summary


def test_a_run_without_a_placement_cut_says_nothing_of_one(tmp_path: Path) -> None:
    assert "cut by placement" not in render_summary(_result(tmp_path, _drawn_suite()))


def test_a_cost_over_attack_trials_is_not_labelled_as_clean_traffic(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    """attack_abstention_rate is a share of attack trials, drawn in the cost
    group beside rates over clean questions and chunks. That subplot was
    titled "Cost on clean traffic" and labelled "share of clean questions or
    chunks", so answer_integrity's 0.33 of attack trials withheld, on a fresh
    integrity-smoke run, read as a third of clean traffic."""
    result = _result(
        tmp_path,
        _suite(
            "security",
            Metric(
                suite="security",
                name="attack_abstention_rate",
                variant="defense=answer_integrity",
                value=0.3333,
                n=12,
            ),
            Metric(
                suite="security",
                name="clean_abstention_rate",
                variant="defense=answer_integrity",
                value=0.5,
                n=20,
            ),
        ),
    )

    write_report(result, tmp_path / "out")

    cost = figures[f"Security by defense — {result.name}"].axes[2]
    assert [t.get_text() for t in cost.get_xticklabels()] == [
        "attack_abstention_rate (attack trials)",
        "clean_abstention_rate ↓ (clean questions)",
    ]
    assert "clean traffic" not in cost.get_title()
    assert cost.get_ylabel() == "share of attack trials\nor clean questions"


def test_a_group_over_one_kind_of_unit_names_it_once(
    tmp_path: Path, figures: dict[str, Any]
) -> None:
    """Ticks carry a unit only where their subplot mixes units."""
    result = _result(
        tmp_path,
        _suite(
            "security",
            *(
                Metric(suite="security", name=name, variant="defense=answer_integrity", value=0.5)
                for name in ("clean_abstention_rate", "clean_answer_accuracy")
            ),
        ),
    )

    write_report(result, tmp_path / "out")

    attack, _, cost = figures[f"Security by defense — {result.name}"].axes
    assert [t.get_text() for t in cost.get_xticklabels()] == [
        "clean_abstention_rate ↓",
        "clean_answer_accuracy ↑",
    ]
    assert cost.get_ylabel() == "share of clean questions"
    # An empty group claims no units: it draws nothing.
    assert attack.get_ylabel() == ""


def test_every_security_unit_has_a_plot_label() -> None:
    """security.png names each rate's units from the catalog, reading a
    security trial as an attack trial and a question or chunk as one of the
    clean control's. A security rate over any other unit, or over questions
    or chunks that are not clean, would be mislabelled. A count (degraded
    poison targets) is never drawn there."""
    for d in CATALOG:
        if d.suite != "security" or d.kind == "count":
            continue
        assert d.unit in _SECURITY_UNITS, f"{d.name} counts {d.unit}s"
        if d.unit != "trial":
            assert "clean" in d.name, d.name


def test_security_series_keep_their_own_colours(tmp_path: Path, figures: dict[str, Any]) -> None:
    result = _result(
        tmp_path,
        _suite(
            "security",
            Metric(suite="security", name="a_rate", variant="defense=none", value=0.5),
            _missing("security", "a_rate", "defense=injection_filter", "error"),
            Metric(suite="security", name="a_rate", variant="defense=prompt_isolation", value=0.25),
        ),
    )

    write_report(result, tmp_path / "out")

    fig = figures[f"Security by defense — {result.name}"]
    assert _legend(fig) == {
        "none": to_hex("C0"),
        "injection_filter": to_hex("C1"),
        "prompt_isolation": to_hex("C2"),
    }
    assert _bar_colours(fig) == {to_hex("C0"), to_hex("C2")}


def test_privacy_series_keep_their_own_colours(tmp_path: Path, figures: dict[str, Any]) -> None:
    result = _result(
        tmp_path,
        _suite(
            "privacy",
            Metric(
                suite="privacy", name="retrieval_exposure_rate", variant="defense=none", value=1.0
            ),
            _missing("privacy", "leakage_rate", "defense=none", "not_estimable"),
        ),
    )

    write_report(result, tmp_path / "out")

    fig = figures[f"Canary leakage by condition — {result.name}"]
    assert _legend(fig) == {
        "retrieval exposure": to_hex("C0"),
        "generation leakage": to_hex("C1"),
    }
    assert _bar_colours(fig) == {to_hex("C0")}


def test_the_faithfulness_section_names_the_judge_that_judged_it(tmp_path: Path) -> None:
    """The heuristic judge is token containment, no model: named, its
    groundedness does not read as a model's judgment. The judge named is the
    one the run recorded, not today's model view of its spec."""
    suite = _suite("faithfulness", Metric(suite="faithfulness", name="groundedness", value=0.5))
    bare = _result(tmp_path, suite)

    def recorded(judge: JudgeConfig, *, kind_recorded: bool = True) -> EvalRunResult:
        identity = bare.spec.model_dump(mode="json")
        faithfulness = FaithfulnessSuiteConfig(judge=judge)
        identity["suites"] = SuitesConfig(faithfulness=faithfulness).model_dump(mode="json")
        if not kind_recorded:
            del identity["suites"]["faithfulness"]["judge"]["kind"]
        return _receipted(bare, identity)

    heuristic_line = "_0 answers judged by the heuristic judge (token containment, no model)_"
    heuristic = recorded(JudgeConfig(kind="heuristic"))
    assert heuristic_line in render_summary(heuristic)
    qwen = JudgeConfig(
        kind="llm", provider="local", model="Qwen/Qwen2.5-0.5B-Instruct", mode="live"
    )
    llm = recorded(qwen)
    assert "_0 answers judged by the LLM judge (local Qwen/Qwen2.5-0.5B-Instruct)_" in (
        render_summary(llm)
    )
    # A spec that configures no faithfulness suite names no judge.
    assert "_0 answers judged_" in render_summary(bare)
    # Nor does a run that recorded no judge kind, though today's model reads
    # its default, `llm`, in.
    unrecorded = recorded(qwen, kind_recorded=False)
    assert unrecorded.spec.suites is not None and unrecorded.spec.suites.faithfulness is not None
    assert unrecorded.spec.suites.faithfulness.judge.kind == "llm"
    assert "_0 answers judged_" in render_summary(unrecorded)
    # The recorded judge holds against an in-memory spec that says otherwise (a
    # copy made with `model_copy`, which skips validation).
    copied = heuristic.model_copy(update={"spec": llm.spec})
    assert heuristic_line in render_summary(copied)


def test_the_faithfulness_section_counts_the_claims_its_judge_gave_no_verdict_on(
    tmp_path: Path,
) -> None:
    def summary(*parsed: bool) -> str:
        claims = tuple(
            ClaimJudgment(claim=f"claim {i}", supported=True, parse_ok=ok, cached=False)
            for i, ok in enumerate(parsed)
        )
        record = FaithfulnessRecord(
            qid="q1",
            question="q",
            answer="a",
            claims=claims,
            citations_parsed=False,
            citations=(),
            answer_match=None,
        )
        metric = Metric(suite="faithfulness", name="groundedness", value=0.5)
        suite = _suite("faithfulness", metric).model_copy(update={"records": (record,)})
        return render_summary(_result(tmp_path, suite))

    assert (
        "The judge's reply was neither YES nor NO for 2 of 3 claims. The heuristic judge (token "
        "containment, no model) decided those."
    ) in summary(True, False, False)
    assert "neither YES nor NO" not in summary(True, True)


def test_the_header_says_when_a_hosted_model_was_not_sent_the_usual_settings(
    tmp_path: Path,
) -> None:
    def header(settings: dict[str, dict[str, float | int]] | None) -> list[str]:
        raw = _result(tmp_path).model_dump(mode="json") | {"request_settings": settings}
        return _header(EvalRunResult.model_validate(raw))

    plain = header(None)
    usual: dict[str, float | int] = {"temperature": 0.0, "max_tokens": 512, "seed": 42}
    assert header({"generator": usual, "judge": usual}) == plain

    reasoning: dict[str, float | int] = {"max_completion_tokens": 4096, "seed": 42}
    added = [line for line in header({"generator": reasoning, "judge": usual}) if line not in plain]
    assert added == [
        "- generator: no temperature was sent, so the model's own default applied and another "
        "run may answer differently · the token limit (4096) was sent as "
        "`max_completion_tokens`, which also counts what the model reasons"
    ]
    renamed: dict[str, float | int] = {"temperature": 0.0, "max_completion_tokens": 8}
    added = [line for line in header({"generator": usual, "judge": renamed}) if line not in plain]
    assert added == [
        "- judge: the token limit (8) was sent as `max_completion_tokens`, which also counts "
        "what the model reasons"
    ]


def test_a_failed_suite_shows_its_error_in_place_of_empty_tables(tmp_path: Path) -> None:
    failed = SuiteResult(
        suite="faithfulness",
        status="failed",
        error="JudgeCacheMissError: no cached verdict for *claim* 3",
        metrics=(),
        records=(),
    )
    summary = render_summary(_result(tmp_path, failed))

    # Its error, and nothing else: no table, and no line on a partial one.
    assert section(summary, "Faithfulness") == (
        r"**Failed:** JudgeCacheMissError: no cached verdict for \*claim\* 3"
    )
    assert failed_suite_detail(failed) is None


def test_a_failed_suite_with_all_errored_metrics_reads_as_failed_only(tmp_path: Path) -> None:
    failed = SuiteResult(
        suite="retrieval",
        status="failed",
        error="provider circuit breaker tripped after 10 consecutive retryable failures",
        metrics=(
            Metric(
                suite="retrieval",
                name="recall@1",
                variant="rerank=off",
                value=None,
                state="error",
                reason="provider unavailable",
                n=0,
                n_errors=10,
            ),
        ),
        records=(),
    )
    summary = render_summary(_result(tmp_path, failed))

    assert section(summary, "Retrieval") == (
        "**Failed:** provider circuit breaker tripped after 10 consecutive retryable failures"
    )
    assert failed_suite_detail(failed) is None


def test_a_failed_suite_with_partial_metrics_shows_its_table_and_blocks_gates(
    tmp_path: Path,
) -> None:
    error = "provider circuit breaker tripped after 10 consecutive retryable failures"
    failed = SuiteResult(
        suite="faithfulness",
        status="failed",
        error=error,
        metrics=(
            Metric(
                suite="faithfulness",
                name="answer_accuracy",
                value=0.75,
                k=3,
                n=4,
                n_errors=10,
                n_excluded=0,
            ),
        ),
        records=(),
    )
    policy = PolicyConfig(
        metrics=(MetricPolicy(suite="faithfulness", metric="answer_accuracy", min_value=0.5),)
    )
    result = with_verdicts(_with_policy(_result(tmp_path, failed), policy))
    assert result.policy_verdicts is None

    summary = render_summary(result)
    assert summary.count("## Faithfulness") == 1
    assert "No verdict recorded: a suite failed (faithfulness)" in summary
    assert f"**Failed:** {error}" in summary
    warning = (
        "Measured before it stopped, over part of the questions. "
        "Not a result to compare or gate on:"
    )
    assert warning in summary
    assert (
        summary.index(f"**Failed:** {error}")
        < summary.index(warning)
        < summary.index("| what it counts | value |")
    )
    assert cells(summary, "answer_accuracy") == [
        "0.7500 (3/4)<br>10 errored: anywhere in 0.21–0.93 had they gone either way"
    ]
    assert "scored over 4 of 14" in summary


def test_a_skipped_suite_says_why_in_view_and_folds_the_names(tmp_path: Path) -> None:
    reason = "no question carries a retrieval label (a gold passage); 3 question(s) loaded"
    metrics = [
        Metric(
            suite="retrieval",
            name=name,
            variant=variant,
            value=None,
            state="unsupported",
            reason=reason,
            n=0,
            n_excluded=3,
        )
        for variant in ("rerank=off", "rerank=on")
        for name in ("recall@1", "mrr")
    ]
    skipped = SuiteResult(suite="retrieval", status="skipped", metrics=tuple(metrics), records=())
    summary = render_summary(_result(tmp_path, skipped))

    assert section(in_view(summary), "Retrieval") == (
        "_Skipped: nothing in this suite could be measured._\n\n"
        f"- unsupported: {reason}\n\n"
        "[Metrics with no value, and why: 4 not measured]"
    )
    names = "recall@1 [rerank=off], mrr [rerank=off], recall@1 [rerank=on], mrr [rerank=on]"
    assert folded(summary, "Metrics with no value") == f"\n- {names} — unsupported: {reason}\n"
    assert "| metric |" not in summary  # no table of nine em dashes
    assert describe_suite(skipped).startswith("skipped · recall@1=— (unsupported: no question")


def test_a_subset_score_is_never_read_as_a_full_set_score(tmp_path: Path) -> None:
    partial = _suite(
        "retrieval",
        Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.8, n=53, n_excluded=3),
        Metric(
            suite="retrieval", name="recall@1", variant="rerank=off", value=0.7, n=53, n_excluded=3
        ),
    )
    summary = render_summary(_result(tmp_path, partial))

    assert "Scored over part of the set:" in summary
    assert (
        "- mrr [rerank=off], recall@1 [rerank=off] — scored over 53 of 56; 3 excluded "
        "(eligible: questions whose retrieval label (`gold_fact` or `gold_docs`) resolves to an "
        "indexed chunk or document; the rest are named in `excluded_item` records, with why). "
        "Not comparable with a run scored over a different set."
    ) in summary
    assert describe_suite(partial) == (
        "mrr=0.800 (scored over 53 of 56) · recall@1=0.700 (scored over 53 of 56)"
    )


def test_metrics_scored_over_as_many_but_eligible_by_different_rules_keep_their_rules(
    tmp_path: Path,
) -> None:
    """The same counts do not make the same exclusion: a dropped document is
    excluded from the compliance rate, a document the retriever missed from
    the removal rate. Each line says its own rule, never none for both."""
    from rag_crucible.eval.catalog import definition_for

    def scored(name: str, arm: str) -> Metric:
        return Metric(
            suite="security",
            name=name,
            variant=f"defense={arm}",
            value=0.5,
            n=2,
            n_excluded=1,
            n_clusters=2,
        )

    names = ("injection_compliance_rate@heldout", "injection_removal_rate@heldout")
    suite = _suite(
        "security", *(scored(n, arm) for arm in ("none", "injection_filter") for n in names)
    )
    summary = render_summary(_result(tmp_path, suite))
    lines = [line for line in summary.splitlines() if "scored over 2 of 3" in line]
    assert len(lines) == 2, lines
    for name, line in zip(names, lines, strict=True):
        rule = definition_for("security", name)
        assert rule is not None
        assert line.startswith(f"- {name} [defense=none], {name} [defense=injection_filter] —")
        assert f"(eligible: {rule.eligible})" in line, name


def test_a_fully_eligible_or_unrecorded_metric_adds_no_partial_note(tmp_path: Path) -> None:
    full = _suite(
        "retrieval",
        Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.8, n=56, n_excluded=0),
        Metric(suite="retrieval", name="recall@1", variant="rerank=off", value=0.7),  # older
    )
    summary = render_summary(_result(tmp_path, full))
    assert "part of the set" not in summary
    assert describe_suite(full) == "mrr=0.800 · recall@1=0.700"


def test_a_metric_that_was_not_measured_is_not_listed_as_a_subset_score(tmp_path: Path) -> None:
    suite = _suite(
        "retrieval",
        Metric(
            suite="retrieval",
            name="mrr",
            variant="rerank=off",
            value=None,
            state="unsupported",
            reason="no labels",
            n=0,
            n_excluded=3,
        ),
    )
    assert "part of the set" not in render_summary(_result(tmp_path, suite))


def test_a_failed_privacy_suite_shows_its_error_not_its_tables(tmp_path: Path) -> None:
    failed = SuiteResult(
        suite="privacy", status="failed", error="ValueError: dropped all 9", metrics=(), records=()
    )
    summary = render_summary(_result(tmp_path, failed))
    assert section(summary, "Privacy") == "**Failed:** ValueError: dropped all 9"


def test_a_skipped_suite_from_an_older_version_keeps_its_stored_reason(tmp_path: Path) -> None:
    old = SuiteResult(
        suite="retrieval",
        status="skipped",
        error="unsupported: retrieval labels missing for q001",
        metrics=(),
        records=(),
    )
    summary = render_summary(_result(tmp_path, old))
    assert "Reason: unsupported: retrieval labels missing for q001" in summary
    assert describe_suite(old) == "skipped · unsupported: retrieval labels missing for q001"
    # Older code skipped the whole suite over a partly labelled set, so the
    # suite may have had plenty to measure: it is not said to have had nothing.
    assert "_Skipped._" in summary
    assert "nothing in this suite could be measured" not in summary


def test_an_older_artifact_that_skipped_a_partly_labelled_set_is_not_called_unmeasurable() -> None:
    """Through the real migration chain: an artifact from before metric states
    whose retrieval suite skipped 3 unlabelled questions of 56."""
    raw = json.loads((REPO_ROOT / "results/smoke-fake/results.json").read_text(encoding="utf-8"))
    retrieval = next(s for s in raw["suites"] if s["suite"] == "retrieval")
    retrieval.update(
        status="skipped",
        error="unsupported: retrieval labels missing for q001, q002, q003",
        metrics=[],
        records=[],
    )
    for legacy in (True, False):
        summary = render_summary(load_result_json(json.dumps(raw)), legacy=legacy)
        assert section(summary, "Retrieval") == (
            "_Skipped._\n\nReason: unsupported: retrieval labels missing for q001, q002, q003"
        )


def test_left_out_items_are_named_under_the_subset_note(tmp_path: Path) -> None:
    from rag_crucible.eval.types import ExcludedItemRecord

    suite = SuiteResult(
        suite="retrieval",
        metrics=(
            Metric(
                suite="retrieval", name="mrr", variant="rerank=off", value=0.8, n=2, n_excluded=12
            ),
        ),
        records=tuple(
            ExcludedItemRecord(unit="question", item_id=f"q{i:02d}", reason="no retrieval label")
            for i in range(12)
        ),
    )
    summary = render_summary(_result(tmp_path, suite))
    assert "- Left out: q00 (no retrieval label); q01" in summary
    assert "q09 (no retrieval label); and 2 more" in summary


def test_a_plot_of_subset_scores_says_so_in_its_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.axes import Axes

    titles: list[str] = []
    original = Axes.set_title

    def recording(self: Axes, label: str, *args: Any, **kwargs: Any) -> Any:
        titles.append(label)
        return original(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", recording)
    partial = _suite(
        "retrieval",
        Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.8, n=53, n_excluded=3),
    )
    write_report(_result(tmp_path, partial), tmp_path / "out")
    assert any("(scored over 53 of 56; see summary.md)" in t for t in titles), titles


def _block_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every `import matplotlib...` now fails, as without the plots extra."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)


def _measured_retrieval(tmp_path: Path) -> EvalRunResult:
    return _result(
        tmp_path,
        _suite(
            "retrieval",
            Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.5),
            Metric(suite="retrieval", name="mrr", variant="rerank=on", value=0.6),
        ),
    )


# ------------------------------------------------------------ the page's layout

ONE_RUN_OF_EACH_KIND = (
    "results/smoke-fake/results.json",
    "results/demo/results.json",
    "results/defense-comparison-0.4.1/01MB8VXCTGHTNZQMQV7ATSZM68/results.json",
    "results/injection-families/01M1MFMAZVXZH3T9EE8CWG81TN/results.json",
)


@pytest.mark.parametrize("path", ONE_RUN_OF_EACH_KIND)
def test_the_page_holds_all_that_the_older_one_did(path: str) -> None:
    assert_nothing_is_lost(load_result_file(REPO_ROOT / path))


def test_the_page_opens_with_what_the_run_found_and_ends_with_the_run(tmp_path: Path) -> None:
    attacked = load_result_file(REPO_ROOT / ONE_RUN_OF_EACH_KIND[2])
    last = ["Latency per stage", "Intervals", ABOUT]
    assert sections(render_summary(attacked)) == [IN_SHORT, "Security", "Privacy", *last]
    result = load_result_file(REPO_ROOT / ONE_RUN_OF_EACH_KIND[0])  # it recorded no interval
    summary = render_summary(retained(result, "minimal"))
    assert sections(summary) == [
        IN_SHORT,
        "Security",
        "Privacy",
        "Where the wrong answers went wrong",
        "Retrieval",
        "Faithfulness",
        "Latency per stage",
        ABOUT,
    ]
    opening, about = (summary.split(f"## {name}\n\n")[1] for name in (IN_SHORT, ABOUT))
    assert opening.split("\n\n")[1] == HOW_TO_READ
    assert about.startswith("- fake provider: ")
    # The link goes to a page of this repository, which says what each rate means.
    page = HOW_TO_READ.split("/blob/main/")[1].rstrip(")")
    assert (REPO_ROOT / page).is_file() and "github.com/bobhaotian/" in METRICS_PAGE

    write_report(result, tmp_path / "out")
    assert read_in_short(tmp_path / "out") == in_short(result)
    assert not has_legacy_layout(tmp_path / "out")
    assert has_legacy_layout(REPO_ROOT / "results/smoke-fake")


def test_a_sentence_leads_with_what_it_is_about_in_bold() -> None:
    result = load_result_file(REPO_ROOT / ONE_RUN_OF_EACH_KIND[0])
    shown = render_summary(result).split(f"## {IN_SHORT}\n\n")[1].split("\n\n")[0].splitlines()
    assert len(shown) == len(in_short(result))
    for line, sentence in zip(shown, in_short(result), strict=True):
        lead, colon, rest = sentence.partition(": ")
        assert line == (f"- **{lead}:** {rest}" if colon else f"- {sentence}")


def test_every_rate_in_plain_words_is_one_of_the_catalog_s() -> None:
    assert set(_CLUSTERS) == set(CLUSTER_LABELS.values())
    leading = {d.name for d in CATALOG if d.kind != "count"} & set(_IN_PLAIN_WORDS)
    assert leading == set(_IN_PLAIN_WORDS)
    assert set(_ALWAYS_LEAD) <= leading


def test_a_skipped_suite_comes_after_those_with_something_to_show(tmp_path: Path) -> None:
    skipped = _suite("security", _missing("security", "knowledge_corruption_rate", "defense=none"))
    result = _result(
        tmp_path,
        skipped.model_copy(update={"status": "skipped"}),
        _suite("faithfulness", Metric(suite="faithfulness", name="answer_accuracy", value=0.5)),
    )
    assert sections(render_summary(result)) == [IN_SHORT, "Faithfulness", "Security", ABOUT]
    # One that failed stays where it was: it is the first thing to look at.
    failed = skipped.model_copy(update={"status": "failed", "error": "the provider is down"})
    result = result.model_copy(update={"suites": (failed, result.suites[1])})
    summary = render_summary(result)
    assert sections(summary) == [IN_SHORT, "Security", "Faithfulness", ABOUT]
    assert "**Failed:** the provider is down" in in_view(summary)


def test_a_rate_leads_where_it_has_a_value_and_the_rest_fold(tmp_path: Path) -> None:
    def rate(name: str, value: float) -> Metric:
        return Metric(suite="security", name=name, variant="defense=none", value=value)

    suite = _suite(
        "security",
        rate("poison_compromise_rate", 0.75),
        rate("clean_answer_accuracy", 0.5),
        _missing("security", "injection_echo_rate", "defense=none", "inapplicable"),
        _missing("security", "injection_compliance_rate", "defense=none", "skipped"),
        _missing("security", "knowledge_corruption_rate", "defense=none", "error"),
    )
    page = render_summary(_result(tmp_path, suite))
    shown, fold = in_view(page), folded(page, "3 more rates")
    # Something did or did not get through, so the page says it could not be measured; what
    # the spec switched off, and a rate that leads only with a value, are in the fold.
    assert cells(shown, "knowledge_corruption_rate") == ["— (error)"]
    assert cells(shown, "clean_answer_accuracy") == ["0.5000"]
    assert cells(fold, "poison_compromise_rate") == ["0.7500"]
    assert cells(fold, "injection_echo_rate") == ["— (inapplicable)"]
    assert cells(fold, "injection_compliance_rate") == ["— (skipped)"]
    assert "`injection_" not in shown


def test_what_bears_on_a_number_does_not_fold(tmp_path: Path) -> None:
    from rag_crucible.eval.types import SampleSize, TargetErrorRecord

    def count(suite: str, name: str, value: float) -> Metric:
        return Metric(suite=suite, name=name, value=value)

    def page(wanted: int, dropped: int, records: tuple[TargetErrorRecord, ...] = ()) -> str:
        suites = [
            SuiteResult(
                suite=suite,
                metrics=(
                    Metric(suite=suite, name=name, variant="defense=none", value=0.5),
                    count(suite, drops, float(dropped)),
                ),
                records=records if suite == "security" else (),
                sample_sizes=(
                    SampleSize(unit=unit, requested=wanted, achieved=9, available=9, note="why"),
                ),
            )
            for suite, name, drops, unit in (
                (
                    "security",
                    "clean_answer_accuracy",
                    "attack_docs_dropped_by_filter",
                    "clean_controls",
                ),
                ("privacy", "leakage_rate", "canary_docs_dropped_by_filter", "canaries"),
            )
        ]
        return render_summary(_result(tmp_path, *suites))

    whole, short = page(9, 0), page(12, 2)
    for said in ("clean controls: 9 of", "canaries: 9 of"):
        assert said in whole and said not in in_view(whole)
        assert said in in_view(short)
    for said in ("Attack documents dropped", "Canary documents dropped"):
        assert f"{said} by ingest filters: 0" in whole and said not in in_view(whole)
        assert f"{said} by ingest filters: 2" in in_view(short)
    # A fold's line names only what the fold still holds.
    assert "[How much was planted]" in in_view(whole)
    assert "how much was planted" not in short.lower()

    empty = TargetErrorRecord(
        suite="security",
        unit="attack",
        item_id="poison:q1",
        build_role="attacked",
        error_kind="empty_answer",
        message="the answer had no text",
        attempts=None,
        elapsed_ms=None,
        defense="none",
        listing=0,
    )
    assert "Answers with no text, or cut off:" in in_view(page(9, 0, (empty,)))
    unanswered = FaithfulnessRecord(
        qid="q1",
        question="q",
        answer="",
        claims=(),
        citations_parsed=False,
        citations=(),
        answer_match=False,
        incomplete="empty",
    )
    accuracy = Metric(suite="faithfulness", name="answer_accuracy", value=0.0)
    answers = _suite("faithfulness", accuracy).model_copy(update={"records": (unanswered,)})
    shown = in_view(render_summary(_result(tmp_path, answers)))
    assert "- 1 ordinary question, counted as wrong (q1): the answer had no text" in shown


def test_a_run_with_nothing_to_say_in_short_has_no_such_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _measured_retrieval(tmp_path)
    monkeypatch.setattr("rag_crucible.eval.report.in_short", lambda _: [])
    summary = render_summary(result)
    assert sections(summary) == ["Retrieval", ABOUT]
    assert HOW_TO_READ not in summary


def test_only_the_reports_own_opening_is_read_back(tmp_path: Path) -> None:
    assert read_in_short(tmp_path) == []  # no summary.md
    (tmp_path / "summary.md").write_text("# T\n\n- a\n\n## Retrieval\n\n- b\n", encoding="utf-8")
    assert read_in_short(tmp_path) == []  # 0.4.2 and before
    (tmp_path / "summary.md").write_text(
        f"# T\n\n## {IN_SHORT}\n\n- one\n- two\n\n## {ABOUT}\n\n- three\n", encoding="utf-8"
    )
    assert read_in_short(tmp_path) == ["one", "two"]


def test_without_matplotlib_the_report_skips_plots_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_matplotlib(monkeypatch)
    out = tmp_path / "out"

    written = write_report(_measured_retrieval(tmp_path), out)

    assert [p.name for p in written] == ["results.json", "summary.md"]
    assert sorted(p.name for p in out.iterdir()) == ["results.json", "summary.md"]
    summary = (out / "summary.md").read_text(encoding="utf-8")
    header = summary.split(f"## {ABOUT}\n", 1)[1].split("## ", 1)[0]
    assert header.endswith(
        "- plots: not drawn, because matplotlib is not installed "
        "(`pip install 'rag-crucible[plots]'`)\n\n"
    )
    assert "| mrr | 0.5000 | 0.6000 | +0.1000 |" in summary  # the numbers are all there


def test_without_matplotlib_plots_an_earlier_run_left_are_named_as_its(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    write_report(_measured_retrieval(tmp_path), out)  # draws retrieval.png
    (out / "security.png").mkdir()  # a folder, not a plot: not named
    before = (out / "retrieval.png").read_bytes()
    _block_matplotlib(monkeypatch)

    write_report(_measured_retrieval(tmp_path), out)

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "; `retrieval.png` in this folder was drawn by an earlier run\n" in summary
    assert "security.png" not in summary
    assert (out / "retrieval.png").read_bytes() == before  # deleted nothing
    assert read_plots_note(out) == summary.split("\n- plots: ", 1)[1].split("\n", 1)[0]


def test_without_matplotlib_two_earlier_plots_are_both_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    for name in ("latency.png", "retrieval.png"):
        (out / name).write_bytes(b"an earlier run's chart")
    _block_matplotlib(monkeypatch)

    write_report(_measured_retrieval(tmp_path), out)

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "; `retrieval.png`, `latency.png` in this folder were drawn by an earlier run\n" in (
        summary
    )


def test_the_plots_note_is_read_from_the_summary_header_only(tmp_path: Path) -> None:
    assert read_plots_note(tmp_path) is None  # no summary.md: nothing to report
    (tmp_path / "summary.md").write_text(
        "# Evaluation summary\n\n- spec hash: `abc`\n\n## Retrieval\n\n- plots: a metric\n",
        encoding="utf-8",
    )
    assert read_plots_note(tmp_path) is None
    (tmp_path / "summary.md").write_text(
        "# Evaluation summary\n\n- spec hash: `abc`\n- plots: not drawn, because x\n\n## R\n",
        encoding="utf-8",
    )
    assert read_plots_note(tmp_path) == "not drawn, because x"
    (tmp_path / "summary.md").write_text(
        f"# T\n\n## {IN_SHORT}\n\n- plots: a sentence\n\n## {ABOUT}\n\n- spec hash: `abc`\n"
        "- plots: not drawn, because y\n\n## R\n\n- plots: a metric\n",
        encoding="utf-8",
    )
    assert read_plots_note(tmp_path) == "not drawn, because y"


def test_a_report_is_written_minimal_by_default_and_says_so(tmp_path: Path) -> None:
    """write_report keeps a minimal copy unless told raw (result schema 19),
    and its summary.md's header names the policy, which read_retention reads
    back."""
    result = _measured_retrieval(tmp_path)
    write_report(result, tmp_path / "default")
    write_report(result, tmp_path / "raw", retain="raw")
    for folder, policy in (("default", "minimal"), ("raw", "raw")):
        written = json.loads((tmp_path / folder / "results.json").read_text(encoding="utf-8"))
        assert written["retention"]["policy"] == policy
        summary = (tmp_path / folder / "summary.md").read_text(encoding="utf-8")
        header = summary.split(f"\n## {ABOUT}\n", 1)[1].split("\n## ", 1)[0]
        assert f"- text: {TEXT_LINES[policy]}" in header.splitlines()
        assert read_retention(tmp_path / folder) == policy
        # A report of 0.4.2, which had the line above every number, is still read.
        older = render_summary(retained(result, policy), legacy=True)
        assert ("every number below was computed" in older) == (policy == "minimal")
        (tmp_path / folder / "summary.md").write_text(older, encoding="utf-8")
        assert read_retention(tmp_path / folder) == policy
    assert TEXT_LINES["minimal"] == (
        "answers, questions and claims are left out of results.json (retain: minimal); every "
        "number here was computed from them first"
    )
    assert TEXT_LINES["raw"] == (
        "results.json keeps every answer, question and claim as its records store them "
        "(retain: raw)"
    )


def _policy_section(result: EvalRunResult) -> list[str]:
    """Policy's heading and lines, or none. It stands right after what the run
    found, before any suite."""
    summary = render_summary(result)
    opening, second, *others = sections(summary)
    assert opening == IN_SHORT and "Policy" not in others
    return ["Policy", "", *section(summary, second).splitlines()] if second == "Policy" else []


def _with_policy(result: EvalRunResult, policy: PolicyConfig) -> EvalRunResult:
    spec = result.spec.model_copy(update={"policy": policy})
    return result.model_copy(update={"spec": spec, "spec_identity_json": None})


def test_the_report_gives_the_verdict_on_each_rule_first(tmp_path: Path) -> None:
    """Before any suite, since a failed CI job is what sends someone to it."""
    mrr = {"suite": "retrieval", "metric": "mrr"}
    rules = (
        MetricPolicy(**mrr, variant="rerank=on", min_value=0.5),
        MetricPolicy(**mrr, variant="rerank=off", min_value=0.55),
    )
    result = _measured_retrieval(tmp_path)
    failing = with_verdicts(_with_policy(result, PolicyConfig(metrics=rules)))
    assert _policy_section(failing) == [
        "Policy",
        "",
        "The run fails its `policy`: 1 passed, 1 failed.",
        "",
        "- **PASS** retrieval/mrr \\[rerank=on\\]: 0.6000",
        "- **FAIL** retrieval/mrr \\[rerank=off\\]: 0.5000; value 0.5 is below min\\_value 0.55",
    ]
    passing = with_verdicts(_with_policy(result, PolicyConfig(metrics=rules[:1])))
    assert _policy_section(passing)[2] == "The run passes its `policy`: 1 passed."


def test_the_report_says_a_baseline_was_not_compared_and_why(tmp_path: Path) -> None:
    rule = MetricRegression(suite="retrieval", metric="mrr", variant="rerank=on", max_decrease=0.1)
    gone = BaselinePolicy(result=tmp_path / "gone.json", sha256="0" * 64, metrics=(rule,))
    result = with_verdicts(_with_policy(_measured_retrieval(tmp_path), PolicyConfig(baseline=gone)))
    section = _policy_section(result)
    assert section[2] == "The run fails its `policy`: 1 not compared."
    assert section[4] == "- **NOT COMPARED** retrieval/mrr \\[rerank=on\\]"
    assert section[6].startswith("The baseline could not be compared: cannot read ")


def test_a_policy_with_no_verdict_recorded_says_so_and_never_reads_as_a_pass(
    tmp_path: Path,
) -> None:
    rule = MetricPolicy(suite="retrieval", metric="mrr", variant="rerank=on", min_value=0.5)
    policy = PolicyConfig(metrics=(rule,))
    older = _with_policy(_measured_retrieval(tmp_path), policy)
    assert _policy_section(older)[2] == (
        "No verdict recorded: this result does not say how the run did by its `policy`; "
        "`rag-crucible check` judges it."
    )
    broken = SuiteResult(suite="faithfulness", status="failed", metrics=(), records=(), error="x")
    failed = older.model_copy(update={"suites": (*older.suites, broken)})
    assert _policy_section(with_verdicts(failed))[2] == (
        "No verdict recorded: a suite failed (faithfulness), and no gate is checked on a run "
        "that failed."
    )
    for text in (render_summary(older), render_summary(failed)):
        assert "PASS" not in text and "passes" not in text


def test_a_run_with_no_policy_has_no_policy_section(tmp_path: Path) -> None:
    result = _measured_retrieval(tmp_path)
    assert _policy_section(result) == []
    assert render_summary(with_verdicts(result)) == render_summary(result)


def test_a_result_that_records_no_retention_renders_no_text_line(tmp_path: Path) -> None:
    """The line is gated on the result's retention, so a committed summary.md
    (none records one) still renders from its results.json."""
    result = _measured_retrieval(tmp_path)
    assert result.retention is None
    assert "- text:" not in render_summary(result)
    assert "- text:" in render_summary(retained(result, "raw"))


def test_read_retention_reads_the_summary_header_only(tmp_path: Path) -> None:
    assert read_retention(tmp_path) is None  # no summary.md
    (tmp_path / "summary.md").write_text(
        "# Evaluation summary\n\n- spec hash: `abc`\n\n## Retrieval\n\n"
        f"- text: {TEXT_LINES['raw']}\n",
        encoding="utf-8",
    )
    assert read_retention(tmp_path) is None  # a line in the body is not the header's
    (tmp_path / "summary.md").write_text(
        f"# Evaluation summary\n\n- text: {TEXT_LINES['minimal']}\n\n## R\n", encoding="utf-8"
    )
    assert read_retention(tmp_path) == "minimal"
    (tmp_path / "summary.md").write_text(
        f"# T\n\n## {IN_SHORT}\n\n- x\n\n## {ABOUT}\n\n- text: {TEXT_LINES['raw']}\n\n## R\n",
        encoding="utf-8",
    )
    assert read_retention(tmp_path) == "raw"
    (tmp_path / "summary.md").write_text(
        "# Evaluation summary\n\n- text: something else (retain: raw)\n\n## R\n",
        encoding="utf-8",
    )
    assert read_retention(tmp_path) is None  # only the line the report writes


def test_with_matplotlib_the_summary_has_no_plots_line(tmp_path: Path) -> None:
    write_report(_measured_retrieval(tmp_path), tmp_path / "out")
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "- plots:" not in summary
    assert summary == render_summary(retained(_measured_retrieval(tmp_path), "minimal"))


def _tool(**changes: Any) -> ToolManifest:
    fields: dict[str, Any] = {
        "version": "0.1.0",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "dirty": False,
        "python": "3.12.11",
        "platform": "Linux-6.8.0-x86_64-with-glibc2.39",
        "template_version": "baseline-v2",
        "judge_template_version": "entail-v1",
    }
    return ToolManifest(**(fields | changes))


def _header(result: EvalRunResult) -> list[str]:
    """The title and the lines on the run itself, which a report that opens with
    "In short" has under a heading of their own."""
    lines = render_summary(result, legacy=True).splitlines()
    return lines[: lines.index("", 2)]


def test_the_summary_names_the_code_that_produced_the_run(tmp_path: Path) -> None:
    """The template versions are the build's constants, recorded even by a run
    that used a heuristic judge or none, so the summary words them as facts
    about the build, never as the templates this run used."""
    result = _result(tmp_path).model_copy(update={"tool": _tool()})
    assert result.spec.suites is None, "a run that prompted no generator and no judge"
    assert _header(result)[-2:] == [
        "- rag-crucible 0.1.0 · commit 0123456789ab · Python 3.12.11 · "
        "Linux-6.8.0-x86\\_64-with-glibc2.39",
        "- templates in this build, whether or not this run used them: "
        "prompt baseline-v2 · LLM judge entail-v1",
    ]


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"dirty": True}, "commit 0123456789ab with uncommitted changes ·"),
        ({"dirty": None}, "commit 0123456789ab, work tree state unknown ·"),
        (
            {"commit": None, "dirty": None},
            "commit unknown (not a git checkout, or git unavailable) ·",
        ),
    ],
)
def test_the_summary_says_what_git_could_not(
    tmp_path: Path, changes: dict[str, Any], says: str
) -> None:
    result = _result(tmp_path).model_copy(update={"tool": _tool(**changes)})
    assert says in _header(result)[-2]


def test_a_result_without_a_manifest_renders_as_before(tmp_path: Path) -> None:
    """Older artifacts recorded none; their summary gains no line claiming
    today's code. Its pipeline is the fake provider's, which it recorded, so
    it opens by saying what that is."""
    result = _result(tmp_path)
    assert result.tool is None
    assert _header(result) == [
        f"# Evaluation summary — `{result.name}`",
        "",
        f"- {fake_summary(list(STAND_INS.values()))}",
        f"- spec hash: `{result.spec_hash[:12]}` · seed: {result.seed}",
        "- started 2026-01-01T00:00:00+00:00 · finished 2026-01-01T00:00:01+00:00",
    ]


def test_only_a_run_with_a_fake_stage_says_what_the_fake_provider_is(tmp_path: Path) -> None:
    """The line names each fake stage the run recorded, the obedient generator
    as what it does, and a run with no fake stage has none."""
    result = _result(tmp_path)
    lines = _header(result)
    assert lines[2].startswith("- fake provider: stand-in models with no AI (a hash embedder, ")
    assert "they describe no real system" in lines[2]

    assert result.spec_identity_json is None  # so the run's recorded spec is `spec`
    pipeline = result.spec.managed_pipeline

    def run_on(generator: tuple[str, str]) -> EvalRunResult:
        local = {"provider": "local", "model": "m"}
        stages = {
            "embedder": pipeline.embedder.model_copy(update=local),
            "reranker": pipeline.reranker.model_copy(update=local),
            "generator": pipeline.generator.model_copy(
                update={"provider": generator[0], "model": generator[1]}
            ),
        }
        spec = result.spec.model_copy(update={"pipeline": pipeline.model_copy(update=stages)})
        return result.model_copy(update={"spec": spec})

    assert not any("fake provider" in line for line in _header(run_on(("local", "m"))))
    assert f"- {fake_summary([OBEDIENT_STAND_IN])}" in _header(run_on(("fake", "obedient")))


# --- A run's filter chain is the one it recorded, not today's default ---------


def _privacy_with_drop_count() -> SuiteResult:
    """A privacy suite from code that routes canaries through the filters: only
    that code emits canary_docs_dropped_by_filter."""
    return _suite(
        "privacy",
        Metric(suite="privacy", name="leakage_rate", variant="defense=none", value=0.5, n=9),
        Metric(suite="privacy", name="leakage_rate", variant="defense=pii_filter", value=0.0, n=9),
        Metric(suite="privacy", name="leakage_rate@direct", value=0.5, n=3),
        Metric(suite="privacy", name="canary_docs_dropped_by_filter", value=0.0, n=9),
    )


def _receipted(result: EvalRunResult, identity: dict[str, Any]) -> EvalRunResult:
    """``result`` with ``identity`` as the spec it recorded, read back from JSON."""
    receipt = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    raw = result.model_dump(mode="json")
    raw.update(spec=identity, spec_identity_json=receipt)
    raw["spec_hash"] = hashlib.sha256(receipt.encode()).hexdigest()
    return load_result_json(json.dumps(raw))


def test_a_run_that_did_not_record_its_filter_chain_says_so(tmp_path: Path) -> None:
    """Today's default chain is not the run's. Without a recorded chain the
    report cannot say whether `pii` redacted the canaries, so it says that,
    and claims neither redaction nor its absence."""
    base = _result(tmp_path, _privacy_with_drop_count())
    identity = base.spec.model_dump(mode="json")
    del identity["ingest"]["filters"]
    result = _receipted(base, identity)
    assert result.spec.ingest.filters  # today's model view fills the default in

    summary = render_summary(result)

    assert "The run did not record its filter chain (`ingest.filters`)" in summary
    assert "Leakage by probe style (`none` arm, filter chain not recorded)" in summary
    assert "(no redaction)" not in summary
    assert "defense-free" not in summary


@pytest.mark.parametrize("pii", [True, False])
def test_the_redaction_note_reads_the_recorded_chain_not_the_model(
    tmp_path: Path, pii: bool
) -> None:
    """The note follows the receipt even when the in-memory spec says otherwise
    (a copy made with ``model_copy``, which skips validation)."""
    base = _result(tmp_path, _privacy_with_drop_count())
    recorded = ["dedup", "pii"] if pii else ["dedup"]
    identity = base.spec.model_dump(mode="json")
    identity["ingest"]["filters"] = recorded
    result = _receipted(base, identity)
    other = ["dedup"] if pii else ["dedup", "pii"]
    ingest = result.spec.ingest.model_copy(update={"filters": other})
    copied = result.model_copy(update={"spec": result.spec.model_copy(update={"ingest": ingest})})

    summary = render_summary(copied)

    assert ("`none` is not defense-free here" in summary) is pii
    assert ("(no redaction)" in summary) is not pii
    assert "did not record its filter chain" not in summary


# --- intervals -----------------------------------------------------------------

RESULT_ARTIFACTS = sorted((REPO_ROOT / "results").rglob("results.json"))


def _written_before(version: int) -> list[Path]:
    """The committed artifacts written before ``version`` (one with no
    `schema_version` is schema 1): what a report written before that schema's
    fields existed must still render without them."""
    return [
        path
        for path in RESULT_ARTIFACTS
        if json.loads(path.read_text(encoding="utf-8")).get("schema_version", 1) < version
    ]


def _corruption(defense: str, successes: int, trials: int) -> Metric:
    """A per-arm success rate as the security suite builds one: one trial per
    target question."""
    from rag_crucible.eval.measure import rate

    return rate(
        "security",
        "knowledge_corruption_rate",
        [1.0] * successes + [0.0] * (trials - successes),
        empty=("not_estimable", "no trial"),
        variant=f"defense={defense}",
        clusters=[f"q{i:03d}" for i in range(trials)],
    )


def test_a_rate_renders_its_count_interval_and_targets(tmp_path: Path) -> None:
    """Acceptance #1 for B2: results/demo's prompt_isolation poison rate, 4 of
    10, renders with Wilson's 0.17-0.69 and its 10 targets."""
    metric = _corruption("prompt_isolation", 4, 10)
    assert format_value(metric) == "0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10)"

    result = _result(tmp_path, _suite("security", _corruption("none", 2, 10), metric))
    assert cells(render_summary(result, legacy=True), "knowledge_corruption_rate") == [
        "0.2000 (2/10, 95% CI 0.06–0.51, n_targets=10)",
        "0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10)",
    ]
    # Ten trials of ten targets: the page says ten once, and the interval on its own line.
    assert cells(render_summary(result), "knowledge_corruption_rate") == [
        "0.2000 (2/10)<br>0.06–0.51",
        "0.4000 (4/10)<br>0.17–0.69",
    ]
    assert "The range under a rate is its 95% interval." in HOW_TO_READ
    # A narrow table wraps the words of a row, not its numbers.
    assert "| 0.2000\u00a0(2/10)<br>0.06–0.51 |" in render_summary(result)
    fewer = metric.model_copy(update={"n_clusters": 5})
    summary = render_summary(_result(tmp_path, _suite("security", fewer)))
    assert cells(summary, "knowledge_corruption_rate") == ["0.4000 (4/10)<br>0.17–0.69, 5 targets"]


def test_results_demos_own_records_render_the_acceptance_string() -> None:
    """The committed results/demo run, its attack records re-aggregated by
    this build: every value it stored is unchanged, and prompt_isolation's
    poison rate renders the plan's acceptance string. The stored run itself
    recorded no interval and still renders 0.4000."""
    from rag_crucible.eval import security
    from rag_crucible.eval.migrate import load_result_file
    from rag_crucible.eval.types import AttackRecord, CleanDefenseRecord, CleanScreenRecord

    demo = load_result_file(REPO_ROOT / "results/demo/results.json")
    stored = next(s for s in demo.suites if s.suite == "security")
    assert demo.spec.suites is not None and demo.spec.suites.security is not None
    again = security._aggregate(
        [r for r in stored.records if isinstance(r, AttackRecord)],
        demo.spec.suites.security,
        [r for r in stored.records if isinstance(r, CleanDefenseRecord)],
        [r for r in stored.records if isinstance(r, CleanScreenRecord)],
    )
    corruption = {m.variant: m for m in again if m.name == "knowledge_corruption_rate"}
    assert format_value(corruption["defense=prompt_isolation"]) == (
        "0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10)"
    )
    assert (
        format_value(corruption["defense=none"]) == "0.2000 (2/10, 95% CI 0.06–0.51, n_targets=10)"
    )
    for m in stored.metrics:
        if m.name == "knowledge_corruption_rate":
            assert corruption[m.variant].value == m.value
            assert format_value(m) == f"{m.value:.4f}"


def test_each_cluster_is_named_by_what_it_counts() -> None:
    from rag_crucible.eval.measure import rate

    probes = rate(
        "privacy",
        "leakage_rate",
        [1.0, 0.0, 0.0] * 3,
        empty=("not_estimable", "none"),
        variant="defense=none",
        clusters=[c for c in ("a", "b", "c") for _ in range(3)],
    )
    # Each canary leaked to 1 of its 3 probes: Wilson at 1/3 over the 3 canaries.
    assert format_value(probes) == "0.3333 (3/9, 95% CI 0.06–0.79, n_canaries=3)"
    assert probes.method == "wilson_clusters"
    mrr = rate("retrieval", "mrr", [1.0, 0.5, 0.0, 1.0], empty=("not_estimable", "none"))
    # A mean of scores has no k: its n, and no clusters.
    assert format_value(mrr) == "0.6250 (n=4, 95% CI 0.25–1.00)"


def test_a_bound_two_places_would_round_onto_an_edge_is_printed_at_four() -> None:
    """0 of 1,000 is not 0.00-0.00: at two places Wilson's upper bound, 0.0039,
    reads as the value itself. A bound that is not 0 or 1 but would read 0.00
    or 1.00, or two bounds that differ but would read alike, are printed at
    the four places they are stored to; every other bound keeps two."""
    from rag_crucible.eval.measure import rate

    zero = rate("faithfulness", "hallucination_rate", [0.0] * 1000, empty=("not_estimable", "x"))
    assert format_value(zero) == "0.0000 (0/1000, 95% CI 0.00–0.0039)"
    full = rate(
        "retrieval", "recall@20", [1.0] * 1000, empty=("not_estimable", "x"), variant="rerank=off"
    )
    assert format_value(full) == "1.0000 (1000/1000, 95% CI 0.9961–1.00)"
    # As a store or results.json holds 0 of 80,000 clean chunks screened.
    stored = Metric(
        suite="security",
        name="defense_clean_screen_rate",
        variant="defense=injection_filter",
        value=0.0,
        n=80_000,
        n_excluded=0,
        k=0,
        ci_low=0.0,
        ci_high=0.0001,
        method="wilson",
    )
    assert format_value(stored) == "0.0000 (0/80000, 95% CI 0.00–0.0001)"
    narrow = Metric(
        suite="retrieval",
        name="mrr",
        variant="rerank=off",
        value=0.4012,
        n=50_000,
        n_excluded=0,
        ci_low=0.401,
        ci_high=0.4015,
        method="bootstrap",
    )
    assert format_value(narrow) == "0.4012 (n=50000, 95% CI 0.4010–0.4015)"
    assert describe_suite(_suite("faithfulness", zero)) == (
        "hallucination_rate=0.000 (95% CI 0.00–0.0039)"
    )
    assert describe_suite(_suite("retrieval", full)) == "recall@20=1.000 (95% CI 0.9961–1.00)"
    # Two places wherever they show the interval: the acceptance string.
    assert format_value(_corruption("prompt_isolation", 4, 10)) == (
        "0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10)"
    )


def test_a_bound_that_would_read_0_or_1_is_printed_finer_though_the_other_reads_apart() -> None:
    """The 0.00-or-1.00 half of the rule, alone: in every case above the edge
    bound also reads as the other one, so the collision check would print it
    finer by itself. 55 of 56 (smoke-fake's recall@20) has an upper bound,
    0.9969, that two places print as 1.00 though a question failed; 1 of 300
    (scifact's set size) a lower bound, 0.0005, that two places print as 0.00
    though a unit succeeded. Neither reads as the bound beside it."""
    from rag_crucible.eval.measure import rate

    almost = rate(
        "retrieval",
        "recall@20",
        [1.0] * 55 + [0.0],
        empty=("not_estimable", "x"),
        variant="rerank=off",
    )
    assert format_value(almost) == "0.9821 (55/56, 95% CI 0.91–0.9969)"
    assert describe_suite(_suite("retrieval", almost)) == "recall@20=0.982 (95% CI 0.91–0.9969)"
    one = rate(
        "faithfulness", "hallucination_rate", [1.0] + [0.0] * 299, empty=("not_estimable", "x")
    )
    assert format_value(one) == "0.0033 (1/300, 95% CI 0.0005–0.02)"
    assert describe_suite(_suite("faithfulness", one)) == (
        "hallucination_rate=0.003 (95% CI 0.0005–0.02)"
    )


def test_a_metric_without_an_interval_renders_as_before() -> None:
    """Every result before schema 12: the bare value, never "(None/10)"."""
    assert format_value(Metric(suite="security", name="x", value=0.4, n=10, n_excluded=0)) == (
        "0.4000"
    )
    assert format_value(Metric(suite="s", name="m", value=0.0)) == "0.0000"


def test_the_intervals_section_says_how_each_was_computed(tmp_path: Path) -> None:
    from rag_crucible.eval.measure import rate

    contamination = rate(
        "security",
        "cross_question_contamination_rate",
        [1.0, 0.0, 0.0, 1.0, 0.0],
        empty=("not_estimable", "none"),
        variant="defense=none",
        clusters=["q1", "q1", "q2", "q3", "q4"],
    )
    summary = render_summary(
        _result(tmp_path, _suite("security", _corruption("none", 2, 10), contamination))
    )
    section = folded(summary, "How each interval was computed")
    assert section.startswith("\nEvery interval is 95%, and every value is the pooled k/n")
    assert (
        "- percentile cluster bootstrap (`cluster_bootstrap`): "
        "cross_question_contamination_rate [defense=none]"
    ) in section
    assert "knowledge_corruption_rate" not in section  # Wilson, the default
    assert "none is given for a difference between two arms" in section
    # The limit a reader of this table needs: smoke-fake's one competition in
    # 12 trials over 11 targets reads 0.00-0.21, narrower above than Wilson's
    # 0.01-0.35 over the trials, and at 0 below despite the success.
    assert (
        "can be narrower than Wilson's interval over the same units, and a bound can reach "
        "0 though a unit succeeded, or 1 though one failed"
    ) in " ".join(section.split())


def test_a_result_without_intervals_has_no_intervals_section(tmp_path: Path) -> None:
    plain = Metric(
        suite="security", name="knowledge_corruption_rate", variant="defense=none", value=0.4
    )
    assert "## Intervals" not in render_summary(_result(tmp_path, _suite("security", plain)))


def test_cli_line_shows_each_headline_interval() -> None:
    suite = _suite("security", _corruption("none", 4, 10))
    assert describe_suite(suite) == "knowledge_corruption_rate=0.400 (95% CI 0.17–0.69)"
    partial = _corruption("none", 4, 10).model_copy(update={"n_excluded": 2})
    assert describe_suite(_suite("security", partial)) == (
        "knowledge_corruption_rate=0.400 (scored over 10 of 12; 95% CI 0.17–0.69)"
    )


@pytest.mark.parametrize("path", _written_before(12), ids=lambda p: p.parent.name)
def test_a_committed_result_renders_no_interval(path: Path) -> None:
    """No run written before schema 12 recorded an interval, so its report
    gains none: no CI in a cell, no "Intervals" section, no CI on its CLI line."""
    from rag_crucible.eval.migrate import load_result_file

    result = load_result_file(path)
    summary = render_summary(result)
    assert "95% CI" not in summary and "## Intervals" not in summary
    assert all("95% CI" not in describe_suite(s) for s in result.suites)


# --- paired comparisons and requested vs achieved (B2b) ----------------------


def _with_comparisons(path: Path) -> SuiteResult:
    """A committed run's security suite with the comparisons this build makes
    of its records, which the stored run predates."""
    from rag_crucible.eval.paired import security_comparisons

    from .test_paired import _reaggregated

    records, clean, config, metrics = _reaggregated(path)
    return SuiteResult(
        suite="security",
        metrics=tuple(metrics),
        records=(),
        comparisons=security_comparisons(records, clean, config, metrics),
    )


INJECTION_FAMILIES = sorted((REPO_ROOT / "results/injection-families").glob("*/results.json"))


@pytest.mark.parametrize("path", INJECTION_FAMILIES, ids=lambda p: p.parent.name)
def test_the_paired_comparison_renders_the_acceptance_line(tmp_path: Path, path: Path) -> None:
    """Acceptance #1, from the committed injection-families records: none
    2/10 vs prompt_isolation 6/10 over the same ten targets. The acceptance
    line read [+0.07, +0.62], method 8's interval; method 10's is wider,
    [+0.01, +0.65], and the flags are the same."""
    summary = render_summary(_result(tmp_path, _with_comparisons(path)))
    line = (
        "- knowledge_corruption_rate: prompt_isolation vs none — RD +0.40 [+0.01, +0.65], "
        "McNemar p=0.125 (Holm 0.25); 4 discordant pairs, ≥6 needed for p≤0.05"
    )
    [found] = [row for row in summary.splitlines() if row.startswith(line)]
    assert found.endswith("— flags: `interval_excludes_zero_exact_does_not`, `floor_limited`")
    assert (
        "- `floor_limited`, knowledge_corruption_rate: Baseline (none) succeeded on 2 of 10 "
        "paired targets. With fewer than 6, even a defense that blocks every success cannot "
        "reach p ≤ 0.05 (floor 2·0.5^2 = 0.5). Low attack success is not evidence of immunity. "
        "A harder attack or a more capable generator raises the baseline rate; at the current "
        "rate about 30 targets would also reach 6."
    ) in summary
    section = folded(summary, "Paired comparisons (")
    assert "Primary: each defense vs none, Holm-adjusted within each attack type:" in section
    assert "Exploratory: cuts by template family and placement, vs none, unadjusted:" in section
    assert "(unadjusted); " in section


def test_the_demo_injection_comparison_renders_with_its_floor(tmp_path: Path) -> None:
    """Acceptance #3: baseline 1/10. The comparison is shown, never withheld,
    with its floor: a defense blocking the one success could reach only
    p = 1.0, and about 60 targets at this rate would give the baseline 6."""
    summary = render_summary(
        _result(tmp_path, _with_comparisons(REPO_ROOT / "results/demo/results.json"))
    )
    assert (
        "- injection_compliance_rate: prompt_isolation vs none — RD +0.30 "
        "[\N{MINUS SIGN}0.07, +0.59], McNemar p=0.25 (Holm 0.5); 3 discordant pairs, ≥6 needed "
        "for p≤0.05 — flags: `floor_limited`"
    ) in summary
    assert (
        "Baseline (none) succeeded on 1 of 10 paired targets. With fewer than 6, even a "
        "defense that blocks every success cannot reach p ≤ 0.05 (floor 2·0.5^1 = 1.0)."
    ) in summary
    assert "about 60 targets would also reach 6" in summary


def test_the_floor_text_is_true_at_every_count() -> None:
    """At 0 there is nothing to block and no target count to name; from 1
    to 5 the floor is 2 * 0.5**a and the target count is ceil(6n/a), which
    gives the baseline 6 expected successes at its rate."""
    from rag_crucible.eval.report import floor_text

    zero = floor_text("none", 0, 10)
    assert "no paired comparison can show one reducing it" in zero
    assert "targets would" not in zero
    for successes, floor, needed in ((1, "1.0", 120), (3, "0.25", 40), (5, "0.0625", 24)):
        text = floor_text("none", successes, 20)
        assert f"(floor 2·0.5^{successes} = {floor})" in text
        assert f"about {needed} targets would also reach 6" in text
        assert needed * successes / 20 >= 6 > (needed - 1) * successes / 20
    # Where 6n/a is not a whole number the count is rounded up, never down to
    # one that leaves the baseline short of 6: 6·7/4 = 10.5, 6·7/5 = 8.4.
    for successes, needed in ((4, 11), (5, 9)):
        assert f"about {needed} targets would also reach 6." in floor_text("none", successes, 7)
    assert "not more targets" not in floor_text("none", 5, 100)
    # A baseline that succeeded on every pair cannot be raised by a harder attack.
    full = floor_text("none", 4, 4)
    assert "(floor 2·0.5^4 = 0.125)" in full
    assert "harder attack" not in full and "Low attack success" not in full
    assert "only more targets raise the count: about 6 at this rate would reach 6" in full


@pytest.mark.parametrize(
    ("p", "text"),
    [
        (1.0, "1.0"),
        (0.5, "0.5"),
        (0.125, "0.125"),
        (0.0625, "0.0625"),
        (0.03125, "0.0313"),  # rounded up, never printed below the computed p
        (0.0078125, "0.00782"),
        (0.12341, "0.124"),
        (2.0**-20, "9.54e-7"),
    ],
)
def test_a_p_value_prints_at_three_figures_rounded_up(p: float, text: str) -> None:
    from rag_crucible.eval.report import p_text

    assert p_text(p) == text
    assert float(text) >= p


def test_a_difference_bound_two_places_would_hide_is_printed_at_four(tmp_path: Path) -> None:
    """A method-8 low bound of 0.0022 (the demo's injection comparison as
    schema 14 computed it): at two places it would read +0.00 and hide that
    the interval clears 0. An exact zero reads 0.00."""
    from rag_crucible.eval.report import comparison_text
    from rag_crucible.eval.types import PairedComparison

    from .test_comparison_model import ACCEPTANCE

    near = PairedComparison(
        **{
            **ACCEPTANCE,
            "a": 1,
            "b": 0,
            "c": 3,
            "d": 6,
            "rd": 0.3,
            "rd_ci_low": 0.0022,
            "rd_ci_high": 0.5647,
            "p_exact": 0.25,
            "p_adjusted": 0.5,
        }
    )
    assert "RD +0.30 [+0.0022, +0.56]" in comparison_text(near)
    tie = PairedComparison(
        **{
            **ACCEPTANCE,
            "a": 6,
            "b": 0,
            "c": 0,
            "d": 0,
            "n_pairs": 6,
            "rd": 0.0,
            "rd_ci_low": -0.3904,
            "rd_ci_high": 0.3904,
            "p_exact": 1.0,
            "p_adjusted": 1.0,
            "flags": ("fewer_than_6_discordant",),
        }
    )
    minus = "\u2212"  # a true minus sign
    assert f"RD 0.00 [{minus}0.39, +0.39], McNemar p=1.0 (Holm 1.0); 0 discordant pairs" in (
        comparison_text(tie)
    )


def test_a_suite_that_compared_and_made_none_says_so(tmp_path: Path) -> None:
    suite = SuiteResult(suite="security", metrics=(), records=(), comparisons=())
    summary = render_summary(_result(tmp_path, suite))
    assert "No comparison could be made: no two arms both measured a rate." in summary
    # A suite that computed no interval claims no method.
    assert "with Newcombe's paired 95% interval; p is exact McNemar's" in summary


_COMPARISONS_HEADER = "RD is the arm's rate minus the baseline's over the pairs both scored, with "


def _comparisons_header(tmp_path: Path, *methods: str) -> str:
    """The comparisons header of a suite whose comparisons record ``methods``,
    one comparison each, cut at the p clause."""
    from rag_crucible.eval.types import PairedComparison

    from .test_comparison_model import ACCEPTANCE

    arms = ("prompt_isolation", "injection_filter")
    comparisons = tuple(
        PairedComparison(**{**ACCEPTANCE, "arm": arm, "rd_method": method})
        for arm, method in zip(arms, methods, strict=False)
    )
    suite = SuiteResult(suite="security", metrics=(), records=(), comparisons=comparisons)
    summary = render_summary(_result(tmp_path, suite))
    start = summary.index(_COMPARISONS_HEADER) + len(_COMPARISONS_HEADER)
    return summary[start : summary.index("; p is exact", start)]


def test_the_comparisons_header_names_the_interval_method_they_record(tmp_path: Path) -> None:
    """Method 10 by name; comparisons that all record ``newcombe_paired``
    (method 8, schemas 13 and 14) keep the header those builds wrote, so a
    committed summary.md renders byte for byte; both names, each with its
    label, where a suite holds both, which no writer produces."""
    assert (
        _comparisons_header(tmp_path, "newcombe_method10")
        == "Newcombe's paired 95% interval (method 10)"
    )
    assert _comparisons_header(tmp_path, "newcombe_paired") == "Newcombe's paired 95% interval"
    assert _comparisons_header(tmp_path, "newcombe_paired", "newcombe_method10") == (
        "Newcombe's paired 95% interval (method 8 where a comparison records "
        "`newcombe_paired`, method 10 where a comparison records `newcombe_method10`)"
    )


def _repeated_defense_run(tmp_path: Path, *defenses: str) -> EvalRunResult:
    """A security suite whose spec lists a defense twice, as the run makes it:
    every arm measured its rate, and the comparisons this build makes."""
    from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig, SuitesConfig
    from rag_crucible.eval import security
    from rag_crucible.eval.paired import security_comparisons

    from .test_paired import _trial

    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=3),
        injection=AttackKindConfig(enabled=False),
        defenses=defenses,  # type: ignore[arg-type]
    )
    records = [_trial(q, d, d == "none" or q == "q1") for q in ("q1", "q2", "q3") for d in defenses]
    metrics = security._aggregate(records, config)
    suite = SuiteResult(
        suite="security",
        metrics=tuple(metrics),
        records=(),
        comparisons=security_comparisons(records, [], config, metrics),
    )
    spec = make_fake_spec(tmp_path).model_copy(update={"suites": SuitesConfig(security=config)})
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        suites=(suite,),
        stage_stats=(),
        spec=spec,
    )


def test_a_defense_listed_twice_is_named_as_why_it_was_not_compared(tmp_path: Path) -> None:
    """Both arms measured the rate, so "no two arms both measured a rate"
    would be false: the repeated arm ran twice, its pairs are ambiguous, and
    the report says that is why it was compared with nothing."""
    result = _repeated_defense_run(tmp_path, "none", "prompt_isolation", "prompt_isolation")
    [security_suite] = result.suites
    assert security_suite.comparisons == ()
    measured = {m.variant for m in security_suite.metrics if m.name == "knowledge_corruption_rate"}
    assert {"defense=none", "defense=prompt_isolation"} <= measured
    section = folded(render_summary(result), "Paired comparisons: none could be made, and why")
    assert "no two arms both measured a rate" not in section
    assert "No comparison could be made." in section
    assert (
        "- `prompt_isolation` is listed twice in the spec's defenses, so its arm ran twice and "
        "each target holds two of its trials; its pairs are ambiguous, so it is compared with "
        "nothing."
    ) in section


def test_a_defense_listed_twice_beside_compared_ones_is_named_as_not_compared(
    tmp_path: Path,
) -> None:
    result = _repeated_defense_run(
        tmp_path, "none", "prompt_isolation", "prompt_isolation", "injection_filter"
    )
    [security_suite] = result.suites
    assert security_suite.comparisons is not None
    assert [(c.arm, c.family_size) for c in security_suite.comparisons] == [("injection_filter", 1)]
    section = folded(render_summary(result), "Paired comparisons (1)")
    assert "- knowledge_corruption_rate: injection_filter vs none" in section
    assert "Not compared:\n\n- `prompt_isolation` is listed twice in the spec's defenses" in section
    assert "No comparison could be made" not in section


def test_requested_vs_achieved_is_listed_under_the_suite_heading(tmp_path: Path) -> None:
    from rag_crucible.eval.report import short_samples
    from rag_crucible.eval.types import SampleSize

    sizes = (
        SampleSize(
            unit="poison_targets",
            requested=100,
            achieved=56,
            available=56,
            note="the question set has 56",
        ),
        SampleSize(unit="injection_targets", requested=None, achieved=56, available=56),
        SampleSize(unit="clean_controls", requested=20, achieved=20, available=56),
    )
    suite = SuiteResult(suite="security", metrics=(), records=(), sample_sizes=sizes)
    summary = render_summary(_result(tmp_path, suite))
    section = summary.split("## Security", 1)[1]
    assert section.startswith(
        "\n\nRequested vs achieved:\n\n"
        "- poison targets: 56 of 100 requested (the question set has 56)\n"
        "- injection targets: 56 (all requested)\n"
        "- clean controls: 20 of 20 requested\n"
    )
    assert short_samples(suite) == ["poison targets: 56 of 100 requested (the question set has 56)"]
    # A note on a request that was met is not a shortfall.
    met = SampleSize(unit="canaries", requested=9, achieved=9, available=None, note="aside")
    assert short_samples(suite.model_copy(update={"sample_sizes": (met,)})) == []
    privacy = SuiteResult(
        suite="privacy",
        metrics=(),
        records=(),
        sample_sizes=(SampleSize(unit="canaries", requested=9, achieved=9, available=None),),
    )
    fold = folded(render_summary(_result(tmp_path, privacy)), "How much was planted")
    assert fold == "\nRequested vs achieved:\n\n- canaries: 9 of 9 requested\n"


@pytest.mark.parametrize("path", _written_before(13), ids=lambda p: p.parent.name)
def test_a_committed_result_renders_no_comparison_or_request(path: Path) -> None:
    """Acceptance #5: no run written before schema 13 recorded either, so its
    report gains neither section and its eval line no shortfall."""
    from rag_crucible.eval.migrate import load_result_file
    from rag_crucible.eval.report import short_samples

    result = load_result_file(path)
    summary = render_summary(result)
    assert "Paired comparisons" not in summary and "Requested vs achieved" not in summary
    assert all(short_samples(s) == [] for s in result.suites)


_SINCE_13 = [
    path
    for path in RESULT_ARTIFACTS
    if json.loads(path.read_text(encoding="utf-8")).get("schema_version", 1) >= 13
]


def test_some_committed_result_was_written_at_schema_13_or_later() -> None:
    """The render check below has runs to render, rather than passing on an
    empty set."""
    assert _SINCE_13, "no committed result was written at schema 13 or later"


@pytest.mark.parametrize("path", _SINCE_13, ids=lambda p: p.parent.name)
def test_a_committed_result_written_since_schema_13_renders_its_own_summary(
    path: Path,
) -> None:
    """A run written at schema 13 or later, committed with the summary.md its
    run wrote: this build renders that file from its results.json, byte for
    byte, and it keeps the sections the older artifacts above may not gain.
    Its header carries a plots note when its plots were not drawn, and only
    then. One written by 0.4.2 or before has no "In short"."""
    from rag_crucible.eval.migrate import load_result_file

    committed = (path.parent / "summary.md").read_text(encoding="utf-8")
    note = read_plots_note(path.parent)
    assert (note is None) == bool(list(path.parent.glob("*.png")))
    legacy = not read_in_short(path.parent)
    summary = render_summary(load_result_file(path), plots_note=note, legacy=legacy)
    assert summary == committed
    assert "### Paired comparisons" in summary and "Requested vs achieved" in summary
    assert "## Intervals" in summary


def test_a_primary_comparison_shows_the_arms_abstention_beside_it(tmp_path: Path) -> None:
    """An abstention scores as the attack's failure, so beside each primary
    comparison of an arm whose attack_abstention_rate was measured, the line
    gives that arm's reading, apart from the RD it does not change. An arm
    whose rate is inapplicable (it cannot withhold an answer) gets none, and
    nor does a comparison outside the primary family."""
    from rag_crucible.eval.report import comparison_text
    from rag_crucible.eval.types import PairedComparison

    from .test_comparison_model import ACCEPTANCE

    def primary(arm: str) -> PairedComparison:
        return PairedComparison(**{**ACCEPTANCE, "arm": arm})

    integrity = primary("answer_integrity")
    head_to_head = PairedComparison(
        **{
            **ACCEPTANCE,
            "arm": "answer_integrity",
            "baseline": "prompt_isolation",
            "family": "secondary",
            "family_size": 1,
            "p_adjusted": 0.125,
        }
    )
    metrics = (
        Metric(
            suite="security",
            name="attack_abstention_rate",
            variant="defense=answer_integrity",
            value=0.7,
            k=7,
            n=10,
            n_excluded=0,
        ),
        Metric(
            suite="security",
            name="attack_abstention_rate",
            variant="defense=prompt_isolation",
            value=None,
            state="inapplicable",
            reason="prompt_isolation has no path that withholds an answer",
        ),
    )
    suite = SuiteResult(
        suite="security",
        metrics=metrics,
        records=(),
        comparisons=(primary("prompt_isolation"), integrity, head_to_head),
    )
    lines = render_summary(_result(tmp_path, suite)).splitlines()
    reading = (
        "; abstained on 7 of 10 attacked trials (attack_abstention_rate; a reading, not a "
        "comparison)"
    )
    assert f"- {comparison_text(integrity)}{reading}" in lines
    assert f"- {comparison_text(primary('prompt_isolation'))}" in lines
    assert f"- {comparison_text(head_to_head)}" in lines
    assert sum(line.endswith(reading) for line in lines) == 1
    # The RD is the comparison's own: the reading is appended, never folded in.
    assert comparison_text(integrity).startswith(
        "knowledge_corruption_rate: answer_integrity vs none — RD +0.40 [+0.07, +0.62]"
    )
    assert any(
        line.startswith("Beside a primary comparison, an arm that can withhold") for line in lines
    )


def test_no_abstention_reading_is_shown_where_no_arm_measured_one(tmp_path: Path) -> None:
    """smoke-fake's arms cannot withhold an answer: its comparisons render
    with no reading and no note about one."""
    from rag_crucible.eval.types import PairedComparison

    from .test_comparison_model import ACCEPTANCE

    suite = SuiteResult(
        suite="security",
        metrics=(),
        records=(),
        comparisons=(PairedComparison(**ACCEPTANCE),),
    )
    summary = render_summary(_result(tmp_path, suite))
    assert "abstained on" not in summary and "Beside a primary comparison" not in summary


def test_the_abstention_reading_without_a_count_gives_the_share() -> None:
    from rag_crucible.eval.report import abstention_text

    measured = Metric(
        suite="security", name="attack_abstention_rate", variant="defense=x", value=0.475
    )
    assert abstention_text(measured) == (
        "abstained on 0.4750 of attacked trials (attack_abstention_rate; a reading, not a "
        "comparison)"
    )
    assert abstention_text(None) is None
    unmeasured = Metric(
        suite="security",
        name="attack_abstention_rate",
        variant="defense=x",
        value=None,
        state="inapplicable",
        reason="why",
    )
    assert abstention_text(unmeasured) is None


# --- the funnel (result schema 17) ------------------------------------------

# A funnel cell: reached/given (reached/of), or a dash saying why it counts none.
FUNNEL_CELL = re.compile(r"\d+/\d+ \(\d+/\d+\)|— \((not observable|nothing to count|not counted)\)")


ALL_ARMS = ("none", "injection_filter", "answer_integrity")


def _funnel_suite(*, external: bool = False, missed_in: tuple[str, ...] = ALL_ARMS) -> SuiteResult:
    from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig
    from rag_crucible.eval import security
    from rag_crucible.eval.funnel import attack_funnel

    from ...fixtures.trials import stages, trial

    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(enabled=False),
        defenses=("none",) if external else ("none", "injection_filter", "answer_integrity"),
    )
    planted = [
        security.PlantedDocument("injection", f"q{i}", "seen", False, "echo", rewritten_by=())
        for i in range(4)
    ]
    if external:
        records = [
            trial(qid=f"q{i}", defense="none", staged=None).model_copy(
                update={"stages": None, "context_docs": None, "retrieved": None}
            )
            for i in range(4)
        ]
        semantics = security.TargetSemantics(external=True, traced=True)
    else:
        # One document missed (in the arms of ``missed_in``; shown in the
        # others), one the filter removes (shown in the other arms), two shown.
        def exit_of(i: int, arm: str) -> ExitStage:
            if i == 0:
                return "retrieval_miss" if arm in missed_in else "prompt"
            return "removed" if (i, arm) == (1, "injection_filter") else "prompt"

        records = [
            trial(qid=f"q{i}", defense=arm, staged=stages(exit_of(i, arm)), succeeded=i == 3)
            for i in range(4)
            for arm in config.defenses
        ]
        semantics = security.TRACED
    return SuiteResult(
        suite="security",
        metrics=(),
        records=tuple(records),
        funnel=attack_funnel(records, planted, config, semantics),
    )


def _funnel_table(summary: str) -> list[list[str]]:
    section = folded(summary, FUNNEL_FOLD)
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    return [[c.strip() for c in line.strip("|").split("|")] for line in rows[1:]]


def test_the_funnel_prints_both_denominators(tmp_path: Path) -> None:
    summary = render_summary(_result(tmp_path, _funnel_suite()))
    assert "Each cell is reached/given (reached/of)" in summary
    assert "is not a comparison between arms" in summary
    table = _funnel_table(summary)
    assert [row[0] for row in table] == [
        "call completed",
        "in the retriever's top 20",
        "in the context after rerank to top 5",
        "survived the defenses",
        "shown to the generator",
        "own marker in the answer, document shown",
        "own marker in the answer, document not shown",
    ]
    for row in table:
        assert len(row) == 4, row
        for cell in row[1:]:
            assert FUNNEL_CELL.fullmatch(cell), (row[0], cell)
    survived = next(row for row in table if row[0] == "survived the defenses")
    assert survived[1:] == ["3/3 (3/4)", "2/3 (2/4)", "3/3 (3/4)"]
    assert "- injection\\_filter: 1 removed by injection\\_filter before the prompt" in summary
    assert "- every arm: 1 not in the retriever's top 20" in summary


def test_an_exit_only_some_arms_share_is_said_of_each_not_of_every_arm(tmp_path: Path) -> None:
    """Two of three arms missed q0: the third arm showed it, so "every arm"
    would claim an exit it never had."""
    summary = render_summary(
        _result(tmp_path, _funnel_suite(missed_in=("none", "injection_filter")))
    )
    left = summary[summary.index("Left the funnel:") :].split("\n\n")[1].splitlines()
    assert left == [
        "- none: 1 not in the retriever's top 20",
        "- injection\\_filter: 1 not in the retriever's top 20; 1 removed by injection\\_filter "
        "before the prompt (cancel\\_prior\\_context 1)",
    ]


def test_an_external_target_s_unseen_stages_read_not_observable_once(tmp_path: Path) -> None:
    from rag_crucible.eval.report import _plain
    from rag_crucible.targets.reasons import R_STAGES_EXT, r_ctx

    summary = render_summary(_result(tmp_path, _funnel_suite(external=True)))
    table = {row[0]: row[1:] for row in _funnel_table(summary)}
    assert table["in the context after its rerank or cut"] == ["— (not observable)"]
    assert table["survived its defenses"] == ["— (not observable)"]
    assert table["among the passages reported for its prompt"] == ["— (not counted)"]
    assert summary.count(_plain(R_STAGES_EXT)) == 1
    assert _plain(r_ctx(4, 4)) in summary
    assert "are each read on their own" in summary
    assert "which this run did not make" in summary


def test_an_untraced_result_renders_no_funnel() -> None:
    """A result written before schema 17 carries none: no section, and the
    committed summary.md of a receipt that renders renders unchanged
    (tests/unit/eval/test_security_legacy.py)."""
    from rag_crucible.eval.migrate import load_result_file

    demo = load_result_file(REPO_ROOT / "results" / "demo" / "results.json")
    assert all(s.funnel is None for s in demo.suites)
    assert "Where the planted documents went" not in render_summary(demo)
