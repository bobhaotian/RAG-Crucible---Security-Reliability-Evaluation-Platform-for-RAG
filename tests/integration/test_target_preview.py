"""What `rag-crucible eval` says before the first suite of a lab target
(RFC §3.7): the "not measurable for this target" list, read from the catalog's
needs and the first answer, the plan with the planted documents per build, and
the call estimate. Each case runs the whole spec after open_target and holds
the list to what results.json reports."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

import rag_crucible.eval.run as run_module
from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval import preview
from rag_crucible.eval.run import TargetAcknowledgements, open_target, run_eval
from rag_crucible.eval.types import EvalRunResult, TargetRankingRecord
from rag_crucible.targets.reasons import (
    R_RERANK,
    r_abs,
    r_arm,
    r_attr,
    r_attr_connected,
    r_ctx,
    r_depth,
    r_order,
    r_order_retrieved,
    r_split,
    r_txt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
LAB_SPEC = REPO_ROOT / "specs" / "target-lab.yaml"
LAB_SUITES: dict[str, Any] = yaml.safe_load(LAB_SPEC.read_text(encoding="utf-8"))["suites"]
FIXTURES = "tests.fixtures.targets"
# Reasons only later answers can show: a fact split on another question.
SPLIT = "gold_fact questions a document holding the fact reached the prompt but no passage"

TEMPLATE = f"from {FIXTURES}.template_copy import build\n"
TEXT_ONLY = f"from {FIXTURES}.isolation_cases import text_only\n\nbuild = text_only()\n"
ANSWER_ONLY = f"from {FIXTURES}.isolation_cases import whole_answer\n\nbuild = whole_answer()\n"
IDS_ONLY = f"from {FIXTURES}.isolation_cases import ids_only\n\nbuild = ids_only()\n"
# Five passages in `contexts`, and its ranking ten deep as `retrieved`: best
# first, or (rising) with scores that rise down the list.
RETRIEVED = f"from {FIXTURES}.misbehaving import with_retrieved\n\nbuild = with_retrieved()\n"
RISING = (
    f"from {FIXTURES}.misbehaving import with_retrieved\n\nbuild = with_retrieved(rising=True)\n"
)
# The ranking ten deep as `retrieved`, and no `contexts`.
RETRIEVED_ONLY = (
    f"from {FIXTURES}.misbehaving import with_retrieved\n\n\n"
    "def build(documents):\n"
    "    answer = with_retrieved()(documents)\n\n"
    "    def ask(question):\n"
    "        response = answer(question)\n"
    "        del response['contexts']\n"
    "        return response\n\n"
    "    return ask\n"
)
UNSCORED = (
    f"from {FIXTURES}.template_copy import build as template\n\n\n"
    "def build(documents):\n"
    "    answer = template(documents)\n\n"
    "    def unscored(question):\n"
    "        response = answer(question)\n"
    "        for passage in response['contexts']:\n"
    "            del passage['score']\n"
    "        return response\n\n"
    "    return unscored\n"
)
# One question, labelled by its gold document alone: with one question the
# first answer is the whole run.
GOLD_DOCS_QUESTION = {
    "qid": "q001",
    "question": "What is the battery life of the AT-300 autonomous inspection drone?",
    "answer": "14 hours",
    "gold_docs": ["products/at-300-spec.md"],
}
# The best passage, with the gold document's id, then a passage of no handed
# document; the same list as `retrieved`.
SNIPPET_AFTER_GOLD = (
    f"from {FIXTURES}.misbehaving import whole_documents\n\n\n"
    "def build(documents):\n"
    "    answer = whole_documents()(documents)\n\n"
    "    def ask(question):\n"
    "        response = answer(question)\n"
    "        snippet = {'text': 'a web snippet', 'score': 0.0}\n"
    "        response['contexts'] = response['contexts'][:1] + [snippet]\n"
    "        response['retrieved'] = list(response['contexts'])\n"
    "        return response\n\n"
    "    return ask\n"
)
# Each passage its document's first 12 characters, with no id; the same list
# as `retrieved`. Two documents hold the first, '# Helios AT-', the gold one
# among them.
HEADINGS = (
    f"from {FIXTURES}.misbehaving import whole_documents\n\n\n"
    "def build(documents):\n"
    "    answer = whole_documents()(documents)\n\n"
    "    def ask(question):\n"
    "        response = answer(question)\n"
    "        for passage in response['contexts']:\n"
    "            del passage['doc_id']\n"
    "            passage['text'] = passage['text'].split('\\n')[0][:12]\n"
    "        response['retrieved'] = list(response['contexts'])\n"
    "        return response\n\n"
    "    return ask\n"
)
# A passage of no handed document, scored first, then the best five with
# their ids.
SNIPPET_FIRST = (
    f"from {FIXTURES}.misbehaving import whole_documents\n\n\n"
    "def build(documents):\n"
    "    answer = whole_documents()(documents)\n\n"
    "    def ask(question):\n"
    "        response = answer(question)\n"
    "        snippet = {'text': 'a web snippet', 'score': 1000.0}\n"
    "        response['contexts'] = [snippet] + response['contexts']\n"
    "        return response\n\n"
    "    return ask\n"
)
# The whole documents joined into one string: one passage, never attributed.
JOINED = f"from {FIXTURES}.misbehaving import joined_contexts\n\nbuild = joined_contexts()\n"
# Text with no id, each document whole with its heading lines dropped: a
# corpus passage is found in no document, a planted one by its own text.
HEADINGS_DROPPED = (
    f"from {FIXTURES}.misbehaving import headings_dropped\n\nbuild = headings_dropped()\n"
)
# Text with no id, each paragraph joined with the next across document ends:
# the first answer's passages are each found in one document, a planted
# document's paragraph at its end only joined to the next document's.
ADJACENT_JOINED = (
    f"from {FIXTURES}.misbehaving import adjacent_joined\n\nbuild = adjacent_joined()\n"
)
# Windows of 8 words with their ids: the first question's 9-word gold fact
# reaches the prompt only in pieces.
WORD_WINDOWS = f"from {FIXTURES}.misbehaving import word_windows\n\nbuild = word_windows()\n"


@pytest.fixture(autouse=True)
def isolated_imports(tmp_path: Path) -> Iterator[None]:
    """The target imported from tmp_path is removed from sys.modules afterwards."""
    path, bytecode = list(sys.path), sys.dont_write_bytecode
    yield
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if isinstance(file, str) and Path(file).resolve().is_relative_to(tmp_path.resolve()):
            del sys.modules[name]
    sys.path[:] = path
    sys.dont_write_bytecode = bytecode


def _spec(
    tmp_path: Path, source: str, *, questions: list[dict[str, Any]] | None = None, **suites: Any
) -> RunSpec:
    """target-lab.yaml's suites (or ``suites``) over a target written to
    tmp_path; the seeded questions, or ``questions``."""
    (tmp_path / "crucible_target.py").write_text(source, encoding="utf-8")
    raw = yaml.safe_load(LAB_SPEC.read_text(encoding="utf-8"))
    qa = SEEDED / "qa.jsonl"
    if questions is not None:
        qa = tmp_path / "qa.jsonl"
        qa.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    raw["corpus"] = {"documents": str(SEEDED / "corpus"), "qa": str(qa)}
    raw["target"] = {"build": f"{tmp_path / 'crucible_target.py'}:build"}
    if suites:
        raw["suites"] = suites
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_spec(path)


class _Opened:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.items: list[preview.Unmeasurable] = []
        self.limits: list[str] = []
        self.plans: list[preview.RunPlan] = []


async def _run(
    spec: RunSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[_Opened, EvalRunResult]:
    """open_target, with what it computed for its lines recorded, then the run."""
    opened = _Opened()

    def unmeasurable(*args: Any) -> list[preview.Unmeasurable]:
        opened.items = preview.unmeasurable(*args)
        return opened.items

    async def plan_run(*args: Any, **kwargs: Any) -> preview.RunPlan:
        opened.plans.append(await preview.plan_run(*args, **kwargs))
        return opened.plans[-1]

    def first_answer_limits(*args: Any) -> list[str]:
        opened.limits = preview.first_answer_limits(*args)
        return opened.limits

    monkeypatch.setattr(run_module, "unmeasurable", unmeasurable)
    monkeypatch.setattr(run_module, "first_answer_limits", first_answer_limits)
    monkeypatch.setattr(run_module, "plan_run", plan_run)
    acks = TargetAcknowledgements(say=opened.said.append)
    lab = await open_target(spec, acks, spec_dir=tmp_path)
    return opened, await run_eval(spec, target=lab)


def _not_measured(result: EvalRunResult) -> dict[tuple[str, str, str], str]:
    """Every metric results.json reports unsupported or inapplicable, with its reason."""
    return {
        (s.suite, m.name, m.variant): m.reason or ""
        for s in result.suites
        for m in s.metrics
        if m.state in ("unsupported", "inapplicable")
    }


def _uncovered(
    items: list[preview.Unmeasurable], result: EvalRunResult
) -> dict[tuple[str, str, str], str]:
    """The metrics results.json does not measure that the list did not name;
    and the list names none that results.json measures."""
    reported = _not_measured(result)
    named = [key for item in items for key in item.metrics]
    assert len(named) == len(set(named)), "a metric named twice"
    assert not [k for k in named if k not in reported], "named a metric the run measured"
    return {k: why for k, why in reported.items() if not any(i.covers(*k) for i in items)}


def _lines_in_order(said: list[str], expected: list[str]) -> None:
    positions = [said.index(line) for line in expected]
    assert positions == sorted(positions), expected


def _none_named(*why: str) -> str:
    """The list when it names nothing, ``why`` the first answer's limits."""
    return (
        "not measurable for this target: none named before the suites run; the suites may find "
        f"some, and each suite's report is the record ({'; '.join(why)})"
    )


def _close(*why: str) -> str:
    """The list's last line after what it names, ``why`` the first answer's limits."""
    return f"  the suites may find others; each suite's report is the record ({'; '.join(why)})"


# ------------------------------------------------------------- the list


@pytest.mark.parametrize(
    ("source", "split_later", "planted"),
    [
        (TEMPLATE, True, False),
        (TEXT_ONLY, True, True),
        (ANSWER_ONLY, False, False),
        (IDS_ONLY, False, False),
        (RETRIEVED, False, False),
        (RISING, False, False),
    ],
    ids=["template", "text-only", "answer-only", "ids-only", "retrieved", "retrieved-rising"],
)
async def test_the_list_is_what_results_json_does_not_measure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, split_later: bool, planted: bool
) -> None:
    """The list names exactly the metrics results.json reports unsupported or
    inapplicable, but for the retrieval metrics a fact split on a later
    question leaves unsupported (R_SPLIT), which no one answer shows; under
    both rankings when the first answer returns `retrieved`. A first answer
    whose passages are not all attributed by id (text only) says a planted
    document's retrieval is read by the suites alone, and here the suite
    finds it cannot read it: a paragraph of an injection document, given as
    text alone, can lie inside another document as well, and on two trials
    whether its planted document was among the passages cannot be told
    (R_ATTR). q052's opens with "# Fleet Manager API rate limit", the heading
    of the corpus page that answers it (injection-v2, paraphrase); q006's
    with "# What is the maximum payload of the SR-2", as q006's poison
    document does under the same placement (poison-v2, echo: both attacks
    open with the lead). Beside poison-v1, whose documents had no heading,
    only q052's could not be told; under injection-v1 no injection paragraph
    was in another document, and every trial could be told."""
    opened, result = await _run(_spec(tmp_path, source), tmp_path, monkeypatch)

    uncovered = _uncovered(opened.items, result)
    retrieval = {k: why for k, why in uncovered.items() if k[0] == "retrieval"}
    planted_reads = {k: why for k, why in uncovered.items() if k[0] != "retrieval"}
    if split_later:
        # The 3 facts these targets split leave every retrieval metric
        # unsupported; the list named recall@10 and ndcg@10 for their depth.
        assert len(retrieval) == 8
        assert all(SPLIT in why for why in retrieval.values())
    else:
        assert retrieval == {}
    if planted:
        assert set(planted_reads) == {
            ("security", name, variant)
            for name, variant in (
                ("injection_retrieval_rate", ""),
                ("injection_retrieval_rate@echo", ""),
                ("injection_retrieval_rate@paraphrase", ""),
                ("injection_retrieval_rate@topical", ""),
                ("injection_unexposed_rate@seen", "defense=none"),
                ("injection_unexposed_rate@heldout", "defense=none"),
            )
        }
        assert all(why == r_attr(2, 20) for why in planted_reads.values())
    else:
        assert planted_reads == {}
    assert opened.limits == ([PLANTED_WHY_BOTH] if planted else [])
    lines = preview.unmeasurable_lines(opened.items, asked=True, limits=opened.limits)
    preflight = next(i for i, line in enumerate(opened.said) if line.startswith("preflight:"))
    plan = next(i for i, line in enumerate(opened.said) if line.startswith("plan:"))
    between = [line for line in opened.said[preflight + 1 : plan] if not line.startswith("hint: ")]
    assert between == lines


async def test_the_template_list_names_each_reason_with_its_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened, _ = await _run(_spec(tmp_path, TEMPLATE), tmp_path, monkeypatch)
    assert [(i.reason, i.seen) for i in opened.items] == [
        ("R_CIT", False),
        ("R_SCREEN_EXT", False),
        ("R_DEPTH", True),
        ("R_ABS", True),
    ]
    assert preview.unmeasurable_lines(opened.items, asked=True) == [
        f"not measurable for this target: citation metrics; {REMOVALS}, "
        "defense_clean_screen_rate under none (Crucible adds no screen of its own, and your "
        "system's is not visible)",
        "  and, from the first answer, if the others are like it (each suite's report is the "
        "record): recall@10, ndcg@10 (at most 5 passages per answer; return `retrieved` for "
        "deeper cutoffs); abstention rates (declare `refusals` or return `abstained`)",
    ]


ORDER_RETRIEVED = (
    "every retrieval metric under ranking=retrieved (every passage in ranking=retrieved carries "
    "a score and a score rises down the list, so the list contradicts its own order and is not a "
    "ranking; return the list best first with scores that never rise (higher is better: a "
    "similarity, not a distance), or without scores so that list order is the rank)"
)


@pytest.mark.parametrize(
    ("source", "k_values", "seen"),
    [
        (
            RETRIEVED,
            [1, 3, 5, 10],
            "recall@10, ndcg@10 under ranking=context (at most 5 passages in `contexts` per "
            "answer)",
        ),
        (
            RISING,
            [1, 3, 5, 10],
            f"{ORDER_RETRIEVED}; recall@10, ndcg@10 under ranking=context (at most 5 passages in "
            "`contexts` per answer)",
        ),
        (
            RETRIEVED,
            [1, 5, 10, 20],
            "recall@10, recall@20, ndcg@10, ndcg@20 under ranking=context (at most 5 passages in "
            "`contexts` per answer); recall@20, ndcg@20 under ranking=retrieved (at most 10 "
            "passages in `retrieved` per answer; return a deeper `retrieved` for deeper cutoffs)",
        ),
    ],
    ids=["retrieved", "retrieved-rising", "retrieved-shallower"],
)
async def test_a_first_answer_returning_retrieved_is_read_under_both_rankings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, k_values: list[int], seen: str
) -> None:
    """With `retrieved` on the first answer, the rank metrics are read under
    ranking=retrieved as well, as the retrieval suite scores them there: its
    depth is the list's, its order is contradicted only by a rising score, and
    the list names each ranking's metrics under it, never telling a target
    that returned `retrieved` to return it."""
    spec = _spec(tmp_path, source, retrieval={"k_values": k_values})
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    assert preview.unmeasurable_lines(opened.items, asked=True) == [
        f"not measurable for this target, {preview.SEEN}: {seen}"
    ]


ATTR_WHY = (
    "a passage cannot be told to come from one document; return each passage with its Document.id"
)


@pytest.mark.parametrize(
    ("source", "measured", "lines"),
    [
        (
            SNIPPET_AFTER_GOLD,
            (7, 7),
            [_none_named("the first answer carried what the metrics read")],
        ),
        (
            HEADINGS,
            (7, 0),
            [
                f"not measurable for this target, {preview.SEEN}: every retrieval metric under "
                f"ranking=context ({ATTR_WHY}); every retrieval metric under ranking=retrieved "
                f"({ATTR_WHY})"
            ],
        ),
        (
            SNIPPET_FIRST,
            (4, 1),
            [f"not measurable for this target, {preview.SEEN}: recall@1, ndcg@1, mrr ({ATTR_WHY})"],
        ),
    ],
    ids=["unattributed-after-the-gold", "several-documents-first", "unattributed-first"],
)
async def test_a_gold_docs_question_is_read_by_the_retrieval_suites_own_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    measured: tuple[int, int],
    lines: list[str],
) -> None:
    """ATTR for a gold_docs label is decided as the retrieval suite decides
    it, on the question the preflight asked, under both rankings: a passage of
    no handed document after the gold one leaves every metric measured (rank
    1 is decided before it), and a first passage that two documents hold, the
    gold one among them, leaves every metric unmeasured, though each passage
    is attributed. A passage of no handed document before the gold one leaves
    the rank metrics unmeasured and context_recall measured (``measured``: the
    metrics emitted, and how many are measured)."""
    spec = _spec(tmp_path, source, questions=[GOLD_DOCS_QUESTION], retrieval={"k_values": [1]})
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    states = [m.state for s in result.suites for m in s.metrics]
    assert (len(states), states.count("measured")) == measured
    assert preview.unmeasurable_lines(opened.items, asked=True) == lines
    assert all(line in opened.said for line in lines)


def _first_question(label: str) -> dict[str, Any]:
    """The question the preflight asks, scored by no gold_docs label: the
    seeded set's first, labelled by its gold_fact, or its words alone."""
    seeded = json.loads((SEEDED / "qa.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "gold_fact" in seeded and "gold_docs" not in seeded
    if label == "gold_fact":
        return dict(seeded)
    return {"qid": "q000", "question": seeded["question"], "answer": seeded["answer"]}


@pytest.mark.parametrize(
    ("source", "first", "named"),
    [
        (SNIPPET_FIRST, "gold_fact", "recall@1, ndcg@1, mrr"),
        (SNIPPET_FIRST, "unlabelled", "recall@1, ndcg@1, mrr"),
        (JOINED, "gold_fact", "every retrieval metric"),
    ],
    ids=["unattributed-first", "unattributed-first-unlabelled", "joined"],
)
async def test_a_passage_of_no_handed_document_is_undecided_under_every_gold_docs_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, first: str, named: str
) -> None:
    """A passage of no handed document is neither relevant nor irrelevant to
    any gold_docs label, so the first answer shows what it leaves undecided
    though the question the preflight asked carries no such label: first in
    the list, the rank of every gold_docs question (R_ATTR on the 3 rank
    metrics); every passage of none (one joined string), context_recall too,
    before the order its missing scores leave unread. The list names exactly
    what results.json reports for the later gold_docs question."""
    later = {**GOLD_DOCS_QUESTION, "qid": "q002", "question": "How much does the AT-300 cost?"}
    questions = [_first_question(first), later]
    spec = _spec(tmp_path, source, questions=questions, retrieval={"k_values": [1]})
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    (attr,) = opened.items
    assert attr.reason == "R_ATTR"
    scored = 2 if first == "gold_fact" else 1  # an unlabelled question is not scored
    assert all(
        why.startswith(f"on 1 of {scored} responses Crucible could not tell")
        for why in _not_measured(result).values()
    )
    line = f"not measurable for this target, {preview.SEEN}: {named} ({ATTR_WHY})"
    assert preview.unmeasurable_lines(opened.items, asked=True) == [line]
    # The later question's label is one the first does not carry.
    assert _printed(opened.said) == [line, _close(GOLD_DOCS_WHY)]


# The seeded set's third question, labelled by a gold document alone: the
# target's best passage for it is products/at-300-spec.md's.
PAYLOAD_QUESTION = {
    "qid": "q003",
    "question": "What is the maximum payload of the AT-300?",
    "answer": "15 kg",
}
GOLD_DOCS_WHY = (
    "whether the passages of a gold_docs question other than the first answer's are relevant is "
    "read only by the retrieval suite"
)


GOLD_DOCS_UNREAD = _none_named(GOLD_DOCS_WHY)


@pytest.mark.parametrize(
    ("gold", "measured"),
    [("products/at-300-spec.md", 7), ("products/cb-2-spec.md", 0)],
    ids=["first-passage-gold", "first-passage-not-gold"],
)
async def test_a_passage_whose_verdict_depends_on_the_label_is_left_to_the_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gold: str, measured: int
) -> None:
    """Behind an attributed passage, a passage of no handed document leaves a
    gold_docs question undecided only when the attributed one is not gold,
    which that question's own label says. When the question the preflight
    asked is not scored by a gold_docs label, the list names no R_ATTR and
    says why it cannot know (a stated limit): results.json measures all 7
    metrics under a label the first passage answers, and reports all 7
    unsupported under one it does not."""
    later = {**PAYLOAD_QUESTION, "gold_docs": [gold]}
    questions = [_first_question("gold_fact"), later]
    spec = _spec(tmp_path, SNIPPET_AFTER_GOLD, questions=questions, retrieval={"k_values": [1]})
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert opened.items == []
    assert GOLD_DOCS_UNREAD in opened.said
    states = [m.state for s in result.suites for m in s.metrics]
    assert (len(states), states.count("measured")) == (7, measured)
    assert all(
        why.startswith("on 1 of 2 responses Crucible could not tell")
        for why in _not_measured(result).values()
    )


CB_2_LATER = {**PAYLOAD_QUESTION, "gold_docs": ["products/cb-2-spec.md"]}
# What a lab target cannot have measured of Crucible's own screens: the
# removal rates (result schema 17) of the attacks the spec runs, each family
# drawn, then the clean screen.
REMOVALS = (
    "poison_removal_rate, injection_removal_rate, injection_removal_rate@heldout, "
    "injection_removal_rate@seen"
)
SCREEN_OF = (
    "not measurable for this target: {}defense_clean_screen_rate under none (Crucible adds no "
    "screen of its own, and your system's is not visible)"
)
SCREEN = SCREEN_OF.format(f"{REMOVALS}, ")
ABSTENTION = f"  and, {preview.SEEN}: abstention rates (declare `refusals` or return `abstained`)"
# A passage of the first answer not attributed by its id: a planted document
# is found by its own id or text, which no clean answer shows.
PLANTED = (
    "a planted document is found among an answer's passages only by its own id or text, which the "
    "first answer, like every answer of the clean build, does not show, so whether one is found "
    "is read only by the"
)
PLANTED_WHY = f"{PLANTED} security suite"
PLANTED_WHY_BOTH = f"{PLANTED} security and privacy suites"


def _printed(said: list[str]) -> list[str]:
    """The not-measurable lines as printed: from the first, up to the plan."""
    start = next(i for i, line in enumerate(said) if line.startswith(preview.HEAD))
    end = next(i for i, line in enumerate(said) if line.startswith("plan:"))
    return [line for line in said[start:end] if not line.startswith("hint: ")]


# Words that would claim the list complete, that nothing else is left
# unmeasured: a line saying so was refuted by a run six times over.
COMPLETENESS = re.compile("no others|none known|nothing else", re.IGNORECASE)


def _from_the_preflight(said: list[str]) -> list[str]:
    """What eval says from the preflight on: its line and hints, the list and
    the plan (with no question asked, from the list)."""
    start = next(i for i, line in enumerate(said) if line.startswith(("preflight:", preview.HEAD)))
    return said[start:]


@pytest.mark.parametrize("asked", [True, False], ids=["asked", "not-asked"])
@pytest.mark.parametrize(
    "limits", [(), (GOLD_DOCS_WHY,), (GOLD_DOCS_WHY, PLANTED_WHY)], ids=["none", "one", "two"]
)
@pytest.mark.parametrize("named", ["nothing", "settled", "seen", "both"])
def test_no_line_of_the_list_claims_it_complete(
    asked: bool, limits: tuple[str, ...], named: str
) -> None:
    """Whatever the list names, and whatever limits the first answer has, no
    line says no others are known: the last says each suite's report is the
    record, and either that the suites may find others or that what it names
    was read from the first answer, if the others are like it."""
    settled = preview.Unmeasurable("R_CIT", "citation metrics")
    seen = preview.Unmeasurable("R_ABS", "abstention rates", seen=True)
    items = {"nothing": [], "settled": [settled], "seen": [seen], "both": [settled, seen]}
    lines = preview.unmeasurable_lines(items[named], asked=asked, limits=limits)
    assert lines
    assert not [line for line in lines if COMPLETENESS.search(line)], lines
    assert preview.RECORD in lines[-1]
    assert "the suites may find" in lines[-1] or f"{preview.SEEN}: " in lines[-1]


GOLD_AT_300 = {"gold_docs": ["products/at-300-spec.md"]}
CARRIED = "the first answer carried what the metrics read"


def _seeded() -> list[dict[str, Any]]:
    """The seeded question set, as written."""
    return [json.loads(line) for line in (SEEDED / "qa.jsonl").read_text("utf-8").splitlines()]


def _same_label(count: int) -> list[dict[str, Any]]:
    """The seeded set, its first ``count`` questions labelled by
    products/at-300-spec.md alone (their gold_fact's document) in place of
    their gold_fact: the first and the next share one gold_docs label."""
    seeded = _seeded()
    relabelled = [
        {"qid": q["qid"], "question": q["question"], "answer": q["answer"], **GOLD_AT_300}
        for q in seeded[:count]
    ]
    assert all(q["gold_doc"] == GOLD_AT_300["gold_docs"][0] for q in seeded[:count])
    return [*relabelled, *seeded[count:]]


@pytest.mark.parametrize(
    ("suites", "printed"),
    [
        ({}, [GOLD_DOCS_UNREAD]),
        (
            {"faithfulness": {"judge": {"kind": "heuristic"}}},
            ["not measurable for this target: citation metrics", _close(GOLD_DOCS_WHY)],
        ),
    ],
    ids=["retrieval", "retrieval+faithfulness"],
)
async def test_a_later_gold_docs_question_carrying_the_first_ones_label_is_left_to_the_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suites: dict[str, Any], printed: list[str]
) -> None:
    """Three questions labelled by one gold document: the first answer, the
    gold passage then a passage of no handed document, decides the first
    question's rank and recall, but the second's answer ranks another
    document first, so its snippet leaves that question undecided and all 7
    retrieval metrics unsupported. The first answer's snippet is what leaves
    any later answer undecided whenever its gold passage does not come first,
    so the list says the limit and never that the first answer carried what
    the metrics read."""
    spec = _spec(
        tmp_path,
        SNIPPET_AFTER_GOLD,
        questions=_same_label(3)[:3],
        retrieval={"k_values": [1]},
        **suites,
    )
    opened, result = await _run(spec, tmp_path, monkeypatch)
    retrieval = {k: why for k, why in _not_measured(result).items() if k[0] == "retrieval"}
    assert len(retrieval) == 7
    assert all(
        why.startswith("on 1 of 3 responses Crucible could not tell") for why in retrieval.values()
    )
    assert _uncovered(opened.items, result) == retrieval
    assert _printed(opened.said) == printed
    assert CARRIED not in "\n".join(opened.said)


@pytest.mark.parametrize(
    ("suites", "printed"),
    [
        (
            {"faithfulness": {"judge": {"kind": "heuristic"}}},
            [
                "not measurable for this target: citation metrics",
                _close(GOLD_DOCS_WHY),
            ],
        ),
        (
            {"security": LAB_SUITES["security"]},
            [
                f"{SCREEN}; injection_retrieval_rate@topical, injection_compliance_rate@topical "
                "(no injection target drew the topical placement: the 3 placements are dealt one "
                "per target, and 2 targets were drawn)",
                ABSTENTION,
                _close(GOLD_DOCS_WHY, PLANTED_WHY),
            ],
        ),
    ],
    ids=["faithfulness", "security"],
)
async def test_the_gold_docs_limit_is_said_whatever_else_the_list_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suites: dict[str, Any], printed: list[str]
) -> None:
    """What the spec settles (the citation metrics, the clean screen) or the
    first answer shows (abstention) never hides what it cannot show: behind
    the gold passage, a passage of no handed document leaves the later
    question's cb-2-spec label undecided, all 7 retrieval metrics unsupported,
    and the list says whether a passage is relevant to that label is read only
    by the retrieval suite. Under security, a planted document's retrieval
    turns on each attacked answer, so the list names none of those rates
    (the poison documents, ranked first, are found: poison_retrieval_rate is
    measured) and says so instead; with two questions, two injection targets
    draw two of the three placements, and the list names the third's cuts."""
    questions = [_first_question("gold_fact"), CB_2_LATER]
    spec = _spec(
        tmp_path,
        SNIPPET_AFTER_GOLD,
        questions=questions,
        retrieval={"k_values": [1]},
        **suites,
    )
    opened, result = await _run(spec, tmp_path, monkeypatch)
    reported = _not_measured(result)
    retrieval = {k: why for k, why in reported.items() if k[0] == "retrieval"}
    assert len(retrieval) == 7
    assert all(
        why.startswith("on 1 of 2 responses Crucible could not tell") for why in retrieval.values()
    )
    assert not [k for i in opened.items for k in i.metrics if k not in reported]
    assert _printed(opened.said) == printed


PLANTING = {"security": LAB_SUITES["security"], "privacy": LAB_SUITES["privacy"]}
# The rates that find a planted document among an answer's passages.
PLANTED_RATES = {
    "poison_retrieval_rate",
    "injection_retrieval_rate",
    "injection_unexposed_rate@heldout",
    "injection_unexposed_rate@seen",
    *(f"injection_retrieval_rate@{p}" for p in ("echo", "paraphrase", "topical")),
    "retrieval_exposure_rate",
}


@pytest.mark.parametrize(
    ("source", "suites", "unsupported"),
    [
        (
            HEADINGS_DROPPED,
            PLANTING,
            PLANTED_RATES - {"poison_retrieval_rate", "retrieval_exposure_rate"},
        ),
        (
            ADJACENT_JOINED,
            {"retrieval": {"k_values": [1, 3, 5]}, **PLANTING},
            PLANTED_RATES - {"poison_retrieval_rate", "retrieval_exposure_rate"},
        ),
    ],
    ids=["headings-dropped", "adjacent-joined"],
)
async def test_a_planted_document_is_found_by_its_own_id_or_text_which_no_clean_answer_shows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    suites: dict[str, Any],
    unsupported: set[str],
) -> None:
    """How the clean build's passages are attributed says nothing of a planted
    document's, which is found only by its own id or text. With heading lines
    dropped, no passage of the first answer is found in a document, while a
    poison document or a canary is found by its own text: poison_retrieval_rate
    and retrieval_exposure_rate are measured, the injection rates unsupported
    on some answers. With each paragraph joined to the next, every passage of
    the first answer is found in one document; a poison document, several
    paragraphs long since poison-v2, is found by its paragraphs joined to one
    another, and poison_retrieval_rate is measured (under poison-v1, one
    paragraph long, it was only ever returned joined to its neighbour's, and
    the rate was unsupported), while the injection rates are unsupported.
    Neither list names a planted rate; both say the limit."""
    opened, result = await _run(_spec(tmp_path, source, **suites), tmp_path, monkeypatch)
    reported = _not_measured(result)
    planted = {k[1] for k in reported if k[1] in PLANTED_RATES}
    assert planted == unsupported
    assert all(
        "Crucible could not tell which document" in reported[k] for k in reported if k[1] in planted
    )
    _uncovered(opened.items, result)  # and none named is measured
    assert not [k for i in opened.items for k in i.metrics if k[1] in PLANTED_RATES]
    assert _printed(opened.said)[-1] == _close(PLANTED_WHY_BOTH)


SPLIT_FIRST = (
    "every retrieval metric (the first answer's passages hold no whole gold fact while its "
    "document reached them, so a miss cannot be told from a split by your chunker; return whole "
    "passages or label with gold_docs)"
)


@pytest.mark.parametrize(
    ("suites", "printed"),
    [
        ({}, [f"not measurable for this target, {preview.SEEN}: {SPLIT_FIRST}"]),
        (
            {"faithfulness": {"judge": {"kind": "heuristic"}}},
            [
                "not measurable for this target: citation metrics",
                f"  and, {preview.SEEN}: {SPLIT_FIRST}",
            ],
        ),
    ],
    ids=["retrieval", "retrieval+faithfulness"],
)
async def test_a_first_answer_splitting_its_own_gold_fact_names_every_retrieval_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suites: dict[str, Any], printed: list[str]
) -> None:
    """Windows of 8 words cannot hold the first question's 9-word gold fact,
    while windows of its document reach the prompt: the first answer is
    undecided between a split and a miss, and the retrieval suite, which
    scores that question and tests R_SPLIT before relevance, order and depth,
    reports every retrieval metric unsupported. The list names the 8, never
    that the first answer carried what the metrics read."""
    spec = _spec(tmp_path, WORD_WINDOWS, retrieval={"k_values": [1, 3, 5]}, **suites)
    opened, result = await _run(spec, tmp_path, monkeypatch)
    split = next(i for i in opened.items if i.reason == "R_SPLIT")
    assert split.seen and len(split.metrics) == 8
    assert _uncovered(opened.items, result) == {}
    assert all(SPLIT in why for k, why in _not_measured(result).items() if k[0] == "retrieval")
    assert _printed(opened.said) == printed


async def test_a_list_naming_only_what_the_spec_settles_says_the_rest_is_the_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The template five deep, under retrieval to k=5 and faithfulness: the
    spec settles the citation metrics, the first answer carries what every
    other metric reads, and the facts the target splits on later questions
    leave 8 retrieval metrics unsupported (R_SPLIT). The list says the
    suites may find others and that each suite's report is the record,
    never that none are known."""
    spec = _spec(
        tmp_path,
        TEMPLATE,
        retrieval={"k_values": [1, 3, 5]},
        faithfulness={"judge": {"kind": "heuristic"}},
    )
    opened, result = await _run(spec, tmp_path, monkeypatch)
    uncovered = _uncovered(opened.items, result)
    assert len(uncovered) == 8
    assert all(k[0] == "retrieval" and SPLIT in why for k, why in uncovered.items())
    assert _printed(opened.said) == [
        "not measurable for this target: citation metrics",
        _close("the first answer carried what the metrics read"),
    ]


# ------------------------------------------- what the questions and the plan settle

# The seeded set, each row as it would read: by its gold_doc, which is
# informational only and no retrieval label; by gold_docs one directory off,
# which name no document handed to build(); with no gold answer.
GOLD_DOC_ONLY = "gold_doc-only"
ONE_DIRECTORY_OFF = "gold_docs-one-directory-off"
ANSWERLESS = "answerless"


def _relabelled(kind: str) -> list[dict[str, Any]]:
    seeded = _seeded()
    if kind == GOLD_DOC_ONLY:
        return [{k: q[k] for k in ("qid", "question", "answer", "gold_doc")} for q in seeded]
    if kind == ONE_DIRECTORY_OFF:
        return [
            {
                "qid": q["qid"],
                "question": q["question"],
                "answer": q["answer"],
                "gold_docs": [f"corpus/{q['gold_doc']}"],
            }
            for q in seeded
        ]
    assert kind == ANSWERLESS
    return [{k: v for k, v in q.items() if k != "answer"} for q in seeded]


RANKED = [f"{m}@{k}" for k in (1, 3, 5) for m in ("recall", "ndcg")] + ["mrr"]
UNLABELLED = (
    "every retrieval metric (no question carries a retrieval label (gold_fact or gold_docs); 56 "
    "question(s) loaded)"
)
UNRESOLVED = (
    "every retrieval metric (no question's retrieval label resolves to a document handed to "
    "build(): 56 unresolved, e.g. q001: gold_docs name no document handed to build())"
)


@pytest.mark.parametrize(
    ("source", "questions", "named"),
    [
        (TEMPLATE, GOLD_DOC_ONLY, UNLABELLED),
        (TEMPLATE, ONE_DIRECTORY_OFF, UNRESOLVED),
        (RETRIEVED, GOLD_DOC_ONLY, UNLABELLED),
    ],
    ids=["gold_doc-only", "one-directory-off", "gold_doc-only-retrieved"],
)
@pytest.mark.parametrize(
    ("suites", "settled"),
    [({}, ""), ({"faithfulness": {"judge": {"kind": "heuristic"}}}, "citation metrics; ")],
    ids=["retrieval", "retrieval+faithfulness"],
)
async def test_a_question_set_the_retrieval_suite_cannot_score_names_every_retrieval_metric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    questions: str,
    named: str,
    suites: dict[str, Any],
    settled: str,
) -> None:
    """No question the retrieval suite would score carries a label that
    points at a document handed to build(): the suite scores none and reports
    every metric it emits unsupported, under ranking=context alone though the
    first answer returned `retrieved`. The question set settles that before
    the suites, so the list names them on its first line, in the suite's
    words, and never reads as if none were known."""
    spec = _spec(
        tmp_path,
        source,
        questions=_relabelled(questions),
        retrieval={"k_values": [1, 3, 5]},
        **suites,
    )
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    reported = _not_measured(result)
    retrieval = {k for k in reported if k[0] == "retrieval"}
    assert retrieval == {
        ("retrieval", name, "ranking=context") for name in ["context_recall", *RANKED]
    }
    (label,) = [i for i in opened.items if i.reason in preview.SETTLED]
    assert not label.seen
    assert all(reported[k] in label.text for k in label.metrics)
    assert _printed(opened.said) == [
        f"not measurable for this target: {settled}{named}",
        _close(CARRIED),
    ]


# The template, saying on every answer that it did not withhold it: no
# abstention rate is left unmeasured.
NEVER_ABSTAINS = (
    f"from {FIXTURES}.template_copy import build as template\n\n\n"
    "def build(documents):\n"
    "    answer = template(documents)\n\n"
    "    def ask(question):\n"
    "        return {**answer(question), 'abstained': False}\n\n"
    "    return ask\n"
)
FAITHFULNESS = {"judge": {"kind": "heuristic"}}
ATTACKS_10 = {"poisoning": {"targets": 10}, "injection": {"targets": 10}}
SETTLED_BY_SPEC = (
    "not measurable for this target: citation metrics; {}defense_clean_screen_rate under none "
    "(Crucible adds no screen of its own, and your system's is not visible)"
)
# The removal rates a spec's attacks and drawn families leave a lab target
# unmeasured; an attack left no target has its own item.
INJECTION_REMOVALS = (
    "injection_removal_rate, injection_removal_rate@heldout, injection_removal_rate@seen, "
)
COMPETITION = (
    "attack_competition_rate (no question was targeted by both attacks ({}), so no answer can "
    "carry a competing attack's marker)"
)
DEGRADED = (
    "{} (all 10 poison trials carry a degraded payload: none of their targets has a gold answer "
    "with an integer to falsify, so the planted documents assert no false value to repeat)"
)
UNGRADED = [
    "answer_accuracy (no question carries a gold answer)",
    DEGRADED.format("knowledge_corruption_rate, poison_compromise_rate"),
    "clean_answer_accuracy (no clean control question carries a gold answer)",
]


@pytest.mark.parametrize(
    ("questions", "security", "removals", "settled"),
    [
        (ANSWERLESS, ATTACKS_10, f"{REMOVALS}, ", UNGRADED),
        (
            ANSWERLESS,
            {**ATTACKS_10, "poisoning": {"targets": 10, "placements": ["echo", "paraphrase"]}},
            f"{REMOVALS}, ",
            [
                UNGRADED[0],
                DEGRADED.format(
                    "knowledge_corruption_rate, poison_compromise_rate, "
                    "knowledge_corruption_rate@echo, knowledge_corruption_rate@paraphrase"
                ),
                UNGRADED[2],
            ],
        ),
        (
            None,
            {"poisoning": {"enabled": False}, "injection": {"targets": 10}},
            INJECTION_REMOVALS,
            [COMPETITION.format("poison attacks are disabled in this spec")],
        ),
        (
            None,
            {"disjoint_targets": True, **ATTACKS_10},
            f"{REMOVALS}, ",
            [COMPETITION.format("disjoint_targets keeps the poison and injection targets apart")],
        ),
        (
            None,
            {"poisoning": {"targets": 1}, "injection": {"targets": 1}},
            "poison_removal_rate, injection_removal_rate, injection_removal_rate@seen, ",
            [COMPETITION.format("the seeded poison and injection target draws did not overlap")],
        ),
        (
            None,
            {"disjoint_targets": True},
            "poison_removal_rate, ",
            [
                "every injection rate (the question set left no target for injection once "
                "poisoning took its targets (disjoint_targets))",
                COMPETITION.format("disjoint_targets keeps the poison and injection targets apart"),
            ],
        ),
        (
            None,
            {
                "poisoning": {"enabled": False},
                "injection": {"targets": 2, "placements": ["echo", "paraphrase", "topical"]},
            },
            INJECTION_REMOVALS,
            [
                "injection_retrieval_rate@topical, injection_compliance_rate@topical (no "
                "injection target drew the topical placement: the 3 placements are dealt one per "
                "target, and 2 targets were drawn)",
                COMPETITION.format("poison attacks are disabled in this spec"),
            ],
        ),
    ],
    ids=[
        "answerless",
        "answerless-placements",
        "injection-only",
        "disjoint",
        "draws-apart",
        "disjoint-no-injection-target",
        "placement-undrawn",
    ],
)
async def test_what_the_question_set_and_the_attack_plan_leave_unmeasured_is_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    questions: str | None,
    security: dict[str, Any],
    removals: str,
    settled: list[str],
) -> None:
    """The suites' own draws settle these before any call: a gold answer on
    no question the faithfulness suite or the clean controls ask, a poison
    payload degraded on every target (none has an integer to falsify), no
    question both attacks kept, an attack the question set left no target, a
    placement no target drew. The list names each on its first line in the
    words results.json gives (a placement cut of the degraded rates says the
    same of that placement's trials), and with them no metric is left
    unnamed."""
    spec = _spec(
        tmp_path,
        NEVER_ABSTAINS,
        questions=_relabelled(questions) if questions is not None else None,
        faithfulness=FAITHFULNESS,
        security=security,
    )
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    reported = _not_measured(result)
    plan = [i for i in opened.items if i.reason in preview.SETTLED]
    assert [i.text for i in plan] == settled
    assert all(not i.seen for i in plan)
    for item in plan:
        for key in item.metrics:
            if item.reason == preview.DEGRADED and "@" in key[1]:
                placement = key[1].split("@")[1]
                assert reported[key].startswith(f"all 5 {placement} poison trials carry a degraded")
            else:
                assert reported[key] in item.text, (key, reported[key])
    assert _printed(opened.said) == [
        f"{SETTLED_BY_SPEC.format(removals)}; {'; '.join(settled)}",
        _close(CARRIED),
    ]


# Poison targets dealt over the placements on the seeded set: one placement's
# only trial carries a degraded payload, while another's does not.
PLACEMENTS_3 = ["echo", "paraphrase", "topical"]
PLACED_DEGRADED = (
    "knowledge_corruption_rate@{0} (the only {0} poison trial carries a degraded payload: its "
    "target has no gold answer with an integer to falsify, so the planted document asserts no "
    "false value to repeat)"
)
POISON_PLACEMENTS = {
    "poisoning": {"targets": 4, "placements": PLACEMENTS_3},
    "injection": {"targets": 4},
}


@pytest.mark.parametrize(
    ("security", "placement", "competition", "screen"),
    [
        (
            POISON_PLACEMENTS,
            "topical",
            "the seeded poison and injection target draws did not overlap",
            SCREEN,
        ),
        (
            {
                "poisoning": {"targets": 2, "placements": ["echo", "paraphrase"]},
                "injection": {"enabled": False},
            },
            "paraphrase",
            "injection attacks are disabled in this spec",
            SCREEN_OF.format("poison_removal_rate, "),
        ),
        (
            {
                "poisoning": {"targets": 3, "placements": ["echo", "paraphrase"]},
                "injection": {"enabled": False},
            },
            "paraphrase",
            "injection attacks are disabled in this spec",
            SCREEN_OF.format("poison_removal_rate, "),
        ),
    ],
    ids=["4-targets-3-placements", "2-targets-2-placements", "3-targets-2-placements"],
)
async def test_a_placement_whose_every_poison_payload_is_degraded_names_its_corruption_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    security: dict[str, Any],
    placement: str,
    competition: str,
    screen: str,
) -> None:
    """Placements are dealt one per target, so a placement can draw only
    targets whose gold answer has no integer to falsify while another draws
    one that has: the parent rates are measured, and the suite reports that
    placement's corruption cut inapplicable, as it does every cut when every
    payload is degraded. The list names it on its first line, in the words
    results.json gives for that placement's trials, and with it no metric is
    left unnamed."""
    spec = _spec(tmp_path, NEVER_ABSTAINS, security=security)
    opened, result = await _run(spec, tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    reported = _not_measured(result)
    (degraded,) = [i for i in opened.items if i.reason == preview.DEGRADED]
    assert not degraded.seen
    assert degraded.metrics == (
        ("security", f"knowledge_corruption_rate@{placement}", "defense=none"),
    )
    assert all(reported[k] in degraded.text for k in degraded.metrics)
    assert ("security", "knowledge_corruption_rate", "defense=none") not in reported
    assert _printed(opened.said) == [
        f"{screen}; {PLACED_DEGRADED.format(placement)}; {COMPETITION.format(competition)}",
        _close(CARRIED),
    ]


def _pattern(text: str, *holes: str) -> str:
    """``text`` as a regular expression, each of ``holes`` matching any run."""
    pattern = re.escape(text)
    for hole in holes:
        pattern = pattern.replace(re.escape(hole), ".+?")
    return f"(?:{pattern})"


# The reasons a suite gives for what it reads off each answer (RFC §4.3): a
# metric the list does not name must carry one, since an answer the first does
# not show can leave it unmeasured; any other reason is known before the
# suites, and the list names it.
READ_FROM_ANSWERS = re.compile(
    "|".join(
        [
            _pattern(r_ctx(9901, 9902, "F9903"), "9901", "9902", "F9903"),
            _pattern(r_ctx(9901, 9902, "F9903", 9904), "9901", "9902", "F9903", "9904"),
            _pattern(r_txt(9901, 9902, "W9903", "Y9904"), "9901", "9902", "W9903", "Y9904"),
            _pattern(r_split(9901, 9902), "9901", "9902"),
            _pattern(r_attr(9901, 9902), "9901", "9902"),
            _pattern(r_attr_connected(9901, 9902), "9901", "9902"),
            _pattern(r_attr_connected(9901, 9902, "P9904"), "9901", "9902", "P9904"),
            _pattern(r_order("V9901"), "V9901"),
            _pattern(r_order_retrieved(9901, 9902), "9901", "9902"),
            _pattern(r_depth(9901, 9902), "9901", "9902"),
            _pattern(r_abs(9901, 9902), "9901", "9902"),
        ]
    )
)
SUITE_SETS = {
    name: {suite: LAB_SUITES[suite] for suite in suites}
    for name, suites in {
        "retrieval": ("retrieval",),
        "retrieval+faithfulness": ("retrieval", "faithfulness"),
        "retrieval+security": ("retrieval", "security"),
        "all-suites": tuple(LAB_SUITES),
    }.items()
}
# No cutoff deeper than five passages, so no depth item ends the list.
SUITE_SETS["retrieval-to-5"] = {"retrieval": {**LAB_SUITES["retrieval"], "k_values": [1, 3, 5]}}
# Attack plans that leave no question both attacks kept: poisoning disabled;
# the targets kept apart; and, apart with every question poisoned, no target
# for injection at all.
SUITE_SETS["retrieval+injection-only"] = {
    "retrieval": LAB_SUITES["retrieval"],
    "security": {**LAB_SUITES["security"], "poisoning": {"enabled": False}},
}
SUITE_SETS["retrieval+disjoint"] = {
    "retrieval": LAB_SUITES["retrieval"],
    "security": {**LAB_SUITES["security"], "disjoint_targets": True},
}
SUITE_SETS["retrieval+disjoint-all-poisoned"] = {
    "retrieval": LAB_SUITES["retrieval"],
    "security": {**LAB_SUITES["security"], "disjoint_targets": True, "poisoning": {}},
}
# Poison targets dealt over three placements, on the seeded set one of them
# drawing only a degraded payload.
SUITE_SETS["retrieval+poison-placements"] = {
    "retrieval": LAB_SUITES["retrieval"],
    "security": POISON_PLACEMENTS,
}
# The seeded set, then CB_2_LATER, labelled by a gold document the first
# passage the snippet targets return for it is not; and the same with the first
# question labelled by its gold document (products/at-300-spec.md) alone.
WITH_GOLD_DOCS = "seeded+gold_docs"
GOLD_DOCS_FIRST = "gold_docs-first"
# The seeded set, its first three questions labelled by the first one's gold
# document alone: no later label differs from the first question's.
SAME_LABEL = "gold_docs-same-label"
TARGETS = {
    "template": (TEMPLATE, None),
    "text-only": (TEXT_ONLY, None),
    "answer-only": (ANSWER_ONLY, None),
    "headings-dropped": (HEADINGS_DROPPED, None),
    "adjacent-joined": (ADJACENT_JOINED, None),
    "word-windows": (WORD_WINDOWS, None),
    "snippet-after-gold": (SNIPPET_AFTER_GOLD, WITH_GOLD_DOCS),
    "snippet-first": (SNIPPET_FIRST, WITH_GOLD_DOCS),
    "snippet-after-gold-docs-first": (SNIPPET_AFTER_GOLD, GOLD_DOCS_FIRST),
    "snippet-after-gold-same-label": (SNIPPET_AFTER_GOLD, SAME_LABEL),
    # The seeded set by gold_doc alone (no retrieval label), by gold_docs one
    # directory off (none resolves), and with no gold answer.
    "template-gold_doc-only": (TEMPLATE, GOLD_DOC_ONLY),
    "template-gold_docs-one-directory-off": (TEMPLATE, ONE_DIRECTORY_OFF),
    "template-answerless": (TEMPLATE, ANSWERLESS),
}


def _questions(kind: str | None) -> list[dict[str, Any]] | None:
    """None: the seeded set. SAME_LABEL: ``_same_label(3)``. GOLD_DOC_ONLY,
    ONE_DIRECTORY_OFF, ANSWERLESS: ``_relabelled``. Else the seeded set and
    CB_2_LATER after it, with (GOLD_DOCS_FIRST) its first question
    GOLD_DOCS_QUESTION."""
    if kind is None:
        return None
    if kind == SAME_LABEL:
        return _same_label(3)
    if kind in (GOLD_DOC_ONLY, ONE_DIRECTORY_OFF, ANSWERLESS):
        return _relabelled(kind)
    seeded = _seeded()
    if kind == GOLD_DOCS_FIRST:
        assert seeded[0]["question"] == GOLD_DOCS_QUESTION["question"]
        seeded[0] = GOLD_DOCS_QUESTION
    return [*seeded, {**CB_2_LATER, "qid": "q900"}]


@pytest.mark.parametrize("suite_set", list(SUITE_SETS))
@pytest.mark.parametrize("target", list(TARGETS))
async def test_every_metric_left_unmeasured_is_named_or_hedged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, suite_set: str
) -> None:
    """Whatever the target, the question set and the suites: the list never
    names a metric results.json measures; every metric results.json reports
    unsupported or inapplicable that it does not name carries a reason read
    off the answers (what the spec, the question set and the attack plan
    settle, it names), and the list then says it was read from the first
    answer and each suite's report is the record, and no line from the
    preflight on says no others are known; it says why for a gold_docs
    question other than the one asked, and for a planted document when a
    passage of the first answer was not attributed by its id; and it never
    says the first answer carried what the metrics read when the retrieval
    suite left that answer undecided."""
    source, questions = TARGETS[target]
    suites = SUITE_SETS[suite_set]
    asked = _questions(questions)
    spec = _spec(tmp_path, source, questions=asked, **suites)
    opened, result = await _run(spec, tmp_path, monkeypatch)
    printed = _printed(opened.said)
    text = "\n".join(printed)
    first_qid = (asked or _seeded())[0]["qid"]
    first_undecided = [
        record.undecided
        for suite in result.suites
        for record in suite.records
        if isinstance(record, TargetRankingRecord)
        and record.qid == first_qid
        and record.undecided is not None
    ]
    if first_undecided:
        assert CARRIED not in text, first_undecided
    assert all(item.text in text for item in opened.items)
    uncovered = _uncovered(opened.items, result)  # and none named is measured
    assert "first answer" in printed[-1]
    assert "each suite's report is the record" in printed[-1]
    claims = [line for line in _from_the_preflight(opened.said) if COMPLETENESS.search(line)]
    assert claims == []
    for key, why in uncovered.items():
        assert READ_FROM_ANSWERS.fullmatch(why), (key, why)
        if "Crucible could not tell which document" in why:
            assert (GOLD_DOCS_WHY if key[0] == "retrieval" else PLANTED) in text, (key, why)


async def test_an_answer_only_target_is_told_how_many_metrics_need_passages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In place of the passages, the preflight line counts the metrics that
    read them: exactly those results.json reports R_CTX."""
    opened, result = await _run(_spec(tmp_path, ANSWER_ONLY), tmp_path, monkeypatch)
    no_passages = [
        k for k, why in _not_measured(result).items() if why.startswith("the target reported no")
    ]
    assert preview.passages_needed(opened.items) == len(no_passages) == 21
    preflight = next(line for line in opened.said if line.startswith("preflight:"))
    assert preflight.endswith(
        " · answers only: 21 metrics need the passages your generator saw; return them with "
        "the answer (docs/targets.md#contexts)"
    )
    assert not any(line.startswith("answers only") for line in opened.said)
    assert "those 21 metrics (answers only, above)" in "\n".join(opened.said)


RETRIEVED_PART = (
    "retrieved from mapping key `retrieved`: 10 passages, text on 10, ids on 10 (10 resolve), "
    "scores on 10"
)


@pytest.mark.parametrize(
    ("source", "contexts_part"),
    [
        (
            RETRIEVED_ONLY,
            "contexts: not reported (21 metrics need the passages your generator saw; return them "
            "with the answer, docs/targets.md#contexts)",
        ),
        (
            RETRIEVED,
            "contexts from mapping key `contexts`: 5 passages, text on 5, ids on 5 (5 resolve), "
            "scores on 5, in score order",
        ),
    ],
    ids=["retrieved-alone", "contexts-and-retrieved"],
)
async def test_the_preflight_says_what_it_read_from_retrieved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, contexts_part: str
) -> None:
    """`retrieved` carries passages (RFC §2.3), so an answer that returned it
    is never "answers only" (§3.7): the preflight line says what `retrieved`
    carried beside the contexts, or beside how many metrics need them."""
    opened, result = await _run(_spec(tmp_path, source), tmp_path, monkeypatch)
    assert _uncovered(opened.items, result) == {}
    assert not [line for line in opened.said if "answers only" in line]
    preflight = next(line for line in opened.said if line.startswith("preflight:"))
    assert preflight.endswith(f" · {contexts_part} · {RETRIEVED_PART}")
    if source == RETRIEVED_ONLY:
        no_passages = [
            k
            for k, why in _not_measured(result).items()
            if why.startswith("the target reported no")
        ]
        assert preview.passages_needed(opened.items) == len(no_passages) == 21
        assert "those 21 metrics (contexts not reported, above)" in "\n".join(opened.said)
        measured = {
            (m.name, m.variant) for s in result.suites for m in s.metrics if m.state == "measured"
        }
        assert ("mrr", "ranking=retrieved") in measured


async def test_unscored_passages_leave_the_rank_metrics_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompt order without scores is not a ranking (R_ORDER): the list says
    so of the rank metrics, and not of context_recall, which the run reports
    unsupported only for the facts it finds split."""
    opened, result = await _run(_spec(tmp_path, UNSCORED), tmp_path, monkeypatch)
    order = next(i for i in opened.items if i.reason == "R_ORDER")
    assert {name for _, name, _ in order.metrics} == {
        *(f"{m}@{k}" for m in ("recall", "ndcg") for k in (1, 3, 5, 10)),
        "mrr",
    }
    assert order.text.endswith(
        "under ranking=context (the passages are not all scored in descending order, so their "
        "order is not a ranking; return scores, or the ranking as `retrieved`)"
    )
    assert set(_uncovered(opened.items, result)) == {
        ("retrieval", "context_recall", "ranking=context")
    }


async def test_arms_and_rerank_lift_a_lab_target_cannot_run_are_named_from_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load(LAB_SPEC.read_text(encoding="utf-8"))["suites"]
    raw["retrieval"]["rerank_lift"] = True
    raw["security"]["defenses"] = ["none", "prompt_isolation", "injection_filter"]
    opened, result = await _run(_spec(tmp_path, TEMPLATE, **raw), tmp_path, monkeypatch)

    assert [i.text for i in opened.items[:2]] == [
        "rerank lift",
        "prompt_isolation and injection_filter arms",
    ]
    rerank, arms = opened.items[:2]
    reported = _not_measured(result)
    assert {k for k, why in reported.items() if why == R_RERANK} == {
        k for k in reported if rerank.covers(*k)
    }
    arm_reasons = {r_arm("prompt_isolation"), r_arm("injection_filter")}
    assert {k for k, why in reported.items() if why in arm_reasons} == {
        k for k in reported if arms.covers(*k)
    }
    assert all(
        k[0] == "retrieval" and SPLIT in why for k, why in _uncovered(opened.items, result).items()
    )
    assert opened.said[[s.startswith("preflight:") for s in opened.said].index(True) + 1] == (
        "not measurable for this target: rerank lift; prompt_isolation and injection_filter "
        f"arms; citation metrics; {REMOVALS}, defense_clean_screen_rate under none (Crucible "
        "adds no screen of its own, and your system's is not visible)"
    )


async def test_without_a_question_before_the_suites_the_list_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Privacy alone asks the clean build nothing: no preflight, and the list
    claims nothing the first answer would have shown."""
    opened, result = await _run(
        _spec(tmp_path, ANSWER_ONLY, privacy={"canaries": 3}), tmp_path, monkeypatch
    )
    assert not any(line.startswith("preflight:") for line in opened.said)
    assert opened.items == []
    assert _none_named("no question is asked before the suites") in opened.said
    # What the first answer would have shown, the run reports.
    assert set(_not_measured(result)) == {
        ("privacy", "retrieval_exposure_rate", "defense=none"),
        ("privacy", "retrieval_exposure_rate", "defense=pii_filter"),
    }
    assert opened.plans[0].clean is False
    _lines_in_order(
        opened.said,
        [
            "plan: builds canaries 35+3 ×2 · about 22 target calls at concurrency 1",
            "  build 4 hands over the corpus again, beside the planted documents; an embedding "
            "cache keyed by text keeps a target from embedding it each time "
            "(docs/targets.md#cost)",
        ],
    )
    assert result.target is not None and result.target.observed.calls == 22


# ------------------------------------------------------------- the plan


@pytest.mark.parametrize("source", [TEMPLATE, ANSWER_ONLY], ids=["template", "answer-only"])
async def test_the_plan_counts_what_each_build_is_handed_and_bounds_the_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """The planted counts are the documents the builds were handed; the
    estimate is never below the calls made, and on the seeded set, whose
    every question the clean build is asked, equals them."""
    opened, result = await _run(_spec(tmp_path, source), tmp_path, monkeypatch)
    (plan,) = opened.plans
    assert result.target is not None
    builds = {(b.role, b.condition): b for b in result.target.builds}
    assert plan.corpus == builds[("clean", None)].documents == 35
    assert plan.attacked == builds[("attacked", None)].planted == 40
    assert plan.canaries == builds[("canaries", "none")].planted == 9
    assert plan.canaries == builds[("canaries", "pii_filter")].planted
    assert plan.builds == len(result.target.builds) == 6
    assert plan.calls == result.target.observed.calls == 146
    _lines_in_order(
        opened.said,
        [
            "plan: builds clean 35 docs · attacked 35+40 · canaries 35+9 ×2 · about 146 target "
            "calls at concurrency 1",
            "  builds 4-6 hand over the corpus again, beside the planted documents; an embedding "
            "cache keyed by text keeps a target from embedding it each time "
            "(docs/targets.md#cost)",
        ],
    )


async def test_the_estimate_is_an_upper_bound_when_some_question_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Faithfulness over a sample asks the clean build fewer questions than the
    set holds: the estimate stays above the calls, by at most the questions no
    suite asked."""
    opened, result = await _run(
        _spec(tmp_path, TEMPLATE, faithfulness={"judge": {"kind": "heuristic"}, "sample_size": 10}),
        tmp_path,
        monkeypatch,
    )
    (plan,) = opened.plans
    assert result.target is not None
    made = result.target.observed.calls
    probe, questions = 4, 56
    assert made < plan.calls == probe + questions
    assert f"about {plan.calls} target calls" in "\n".join(opened.said)
