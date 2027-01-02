"""Reading a summary.md in a test: a rate's row, what folds, what is in view, and
whether the page still holds all that the one of 0.4.2 and before did."""

from __future__ import annotations

import re

from rag_crucible.eval.catalog import definition_for
from rag_crucible.eval.report import (
    FUNNEL_HEADING,
    TARGET_NO_COMPARISON,
    interval_detail,
    render_summary,
)
from rag_crucible.eval.types import EvalRunResult, Metric

_FOLD = re.compile(r"<details>\n<summary>(.*?)</summary>\n(.*?)\n</details>\n", re.DOTALL)

# What the page now says in other words: a heading that became the line of a fold, a line
# that named its place on the page, and a sentence that became a row.
_RESTATED = (
    "Not measured:",
    "Scored over part of the set:",
    "### Paired comparisons",
    FUNNEL_HEADING,
    TARGET_NO_COMPARISON,
    "- text: answers, questions and claims are left out of results.json",
    "Answers carrying another canary's secret (cross_canary_leakage_rate",
    "`pii` is in `ingest.filters`, so canaries were redacted at ingestion",
)


def cells(summary: str, rate: str) -> list[str]:
    """The cells of a rate's one table row, after the cell that names it: with its
    name, or with plain words over its name. A space that does not break is given
    as a space."""
    named = re.compile(rf"\| (?:{re.escape(rate)}|[^|]*`{re.escape(rate)}`) \| (.*) \|")
    rows = [row[1] for line in summary.splitlines() if (row := named.fullmatch(line))]
    assert len(rows) == 1, (rate, rows)
    return rows[0].replace("\u00a0", " ").split(" | ")


def folded(summary: str, starts: str) -> str:
    """What folds under the one line that starts with these words."""
    bodies = [body for title, body in _FOLD.findall(summary) if title.startswith(starts)]
    assert len(bodies) == 1, (starts, [title for title, _ in _FOLD.findall(summary)])
    return str(bodies[0])


def in_view(summary: str) -> str:
    """The page as it opens, every fold shut. Its lines stay."""
    return _FOLD.sub(r"[\1]\n", summary)


def sections(summary: str) -> list[str]:
    return [line.removeprefix("## ") for line in summary.splitlines() if line.startswith("## ")]


def section(summary: str, title: str) -> str:
    """What stands under a heading, up to the next of its kind."""
    return summary.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0].strip("\n")


def assert_nothing_is_lost(result: EvalRunResult) -> None:
    """Every line of the page that 0.4.2 wrote is on this one, folded or not, but
    for its tables and the lines in ``_RESTATED``; and every rate is there with
    its value, its counts and its interval, or with the reason that it has none."""
    lines = {_said_once(line) for line in render_summary(result).splitlines()}
    before = map(_said_once, render_summary(result, legacy=True).splitlines())
    gone = [x for x in before if x not in lines and not x.startswith(("|", *_RESTATED))]
    if "| metric | context | retrieved |" not in lines:  # no ranking had a value to show
        gone = [x for x in gone if not x.startswith("Scored on what the target's answers")]
    assert gone == [], gone
    for metric in (m for suite in result.suites for m in suite.metrics):
        definition = definition_for(metric.suite, metric.name)
        if definition is not None and definition.kind == "count":
            continue  # a sentence, which the comparison above holds
        if metric.name.startswith("leakage_rate@"):
            continue  # one line for all of them, held there too
        assert any(_says(line, metric) for line in lines), metric


def _said_once(line: str) -> str:
    """A line without a cluster count that only repeats its ``n``, which the page
    leaves out."""
    return re.sub(r"(/)(\d+)(, [^()]*), n_\w+=\2\)", r"\1\2\3)", line)


def _says(line: str, metric: Metric) -> bool:
    label = f"{metric.name} [{metric.variant}]" if metric.variant else metric.name
    if metric.value is None:
        return label in line and f" — {metric.state}: " in line
    detail = interval_detail(metric).replace("95% CI ", "")  # said once, above the tables
    parts = [part for part in detail.split(", ") if not part.startswith("n_")]
    if metric.n_clusters not in (None, metric.n):  # "n_canaries=9", or "9 secrets"
        parts.append(f"{metric.n_clusters}")
    named = re.search(rf"(?<![\w@]){re.escape(metric.name)}(?![\w@])", line)
    return bool(named) and all(part in line for part in (f"{metric.value:.4f}", *parts))
