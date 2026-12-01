"""scripts/recompute_experiments.py: the experiment pages' numbers, recomputed.

The two pages under docs/experiments/ report rates and tests from committed
runs. The script recomputes every one from the runs' attack records with this
build's own aggregation and comparisons; these tests pin the numbers the
policy's acceptance names, and check that each page holds exactly what the
script writes and quotes no number it neither prints nor cites.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from math import comb
from pathlib import Path

import pytest

from scripts import recompute_experiments as rx


def test_the_injection_families_primary_row_is_the_acceptance_table() -> None:
    """poison none 2/10 vs prompt_isolation 6/10 over the same ten targets:
    RD +0.40 [+0.07, +0.62], exact McNemar 0.125, Holm 0.25 over m = 2."""
    run = rx.injection_families()
    found = run.comparison("knowledge_corruption_rate", "prompt_isolation")
    assert (found.a, found.b, found.c, found.d) == (2, 0, 4, 4)
    assert (found.rd, found.rd_ci_low, found.rd_ci_high) == (0.4, 0.0746, 0.6172)
    assert (found.p_exact, found.p_adjusted, found.family_size) == (0.125, 0.25, 2)
    standing = rx.split_blocks()["standing"]
    [row] = [line for line in standing.splitlines() if "raises corruption" in line]
    assert row == (
        "| `prompt_isolation` raises corruption | primary | 2/10 vs 6/10 | paired: same 10 "
        "targets, one index | exact McNemar | RD +0.40 [+0.07, +0.62] (Newcombe); per arm "
        "(Wilson) 0.06–0.51 vs 0.31–0.83 | 0.125 | 0.25 (m = 2) |"
    )
    assert rx.split_blocks()["primary"].splitlines()[0] == (
        "- knowledge_corruption_rate: prompt_isolation vs none — RD +0.40 [+0.07, +0.62], "
        "McNemar p=0.125 (Holm 0.25); 4 discordant pairs, ≥6 needed for p≤0.05 — flags: "
        "`interval_excludes_zero_exact_does_not`, `floor_limited`"
    )


def test_the_seen_vs_held_out_row_is_unpaired_and_exploratory() -> None:
    standing = rx.split_blocks()["standing"]
    [row] = [line for line in standing.splitlines() if line.startswith("| Screening")]
    assert row == (
        "| Screening: seen vs held-out, `injection_filter` | exploratory, unadjusted | "
        "10/10 vs 2/10 | unpaired: disjoint target sets | Fisher exact | per arm (Wilson): "
        "0.72–1.00 vs 0.06–0.51 | 7.15e-4 | — |"
    )


def test_the_two_injection_families_runs_must_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both runs are cited as one result, so the script refuses if they differ."""
    first = rx.load_run(rx.INJECTION_FAMILIES[0])
    flipped = first.records[0].model_copy(update={"succeeded": not first.records[0].succeeded})
    other = rx.Run(
        first.path,
        first.spec_hash,
        first.seed,
        first.config,
        (flipped, *first.records[1:]),
        first.metrics,
        first.comparisons,
    )
    runs = {rx.INJECTION_FAMILIES[0]: first, rx.INJECTION_FAMILIES[1]: other}
    monkeypatch.setattr(rx, "load_run", runs.__getitem__)
    with pytest.raises(ValueError, match="no longer give identical outcomes"):
        rx.injection_families()


def test_the_degraded_targets_are_re_derived_from_the_gold_answers() -> None:
    run = rx.injection_families()
    assert rx.degraded_targets(run) == ["q031", "q034", "q035", "q036"]
    current = rx.under_current_rule(run)
    rates = [current.metric("knowledge_corruption_rate", d) for d in rx.DEFENSES]
    assert [(m.k, m.n, m.n_excluded) for m in rates] == [(2, 6, 4), (6, 6, 4), (3, 6, 4)]
    found = current.comparison("knowledge_corruption_rate", "prompt_isolation")
    # The exact test and Holm are unchanged (the four dropped pairs were
    # concordant-clean); the difference is over 6 pairs, not 10.
    assert (found.a, found.b, found.c, found.d) == (2, 0, 4, 0)
    assert (found.p_exact, found.p_adjusted) == (0.125, 0.25)
    assert found.rd == 0.6667


@pytest.mark.parametrize(
    ("k1", "n1", "k2", "n2", "p"),
    [
        # Only the observed table and its mirror are as extreme: 2 * C(10,2) / C(20,12).
        (10, 10, 2, 10, Fraction(2 * comb(10, 2), comb(20, 12))),
        (2, 10, 4, 10, None),
        (0, 20, 0, 20, Fraction(1)),
    ],
)
def test_fisher_exact(k1: int, n1: int, k2: int, n2: int, p: Fraction | None) -> None:
    computed = rx.fisher_exact(k1, n1, k2, n2)
    if p is not None:
        assert computed == pytest.approx(float(p), rel=1e-12)
    assert computed == rx.fisher_exact(k2, n2, k1, n1)  # symmetric in the arms
    assert computed == rx.fisher_exact(n1 - k1, n1, n2 - k2, n2)  # and in the outcome


def test_fisher_exact_on_known_tables() -> None:
    # R: fisher.test(matrix(c(2, 8, 4, 6), 2))$p.value = 0.6284...
    assert rx.fisher_exact(2, 10, 4, 10) == pytest.approx(0.628482972, abs=1e-9)
    # 2 of 20 against 0 of 20: (C(20,2) + C(20,2)) / C(40,2)
    assert rx.fisher_exact(2, 20, 0, 20) == pytest.approx(2 * comb(20, 2) / comb(40, 2))
    with pytest.raises(ValueError, match="out of range"):
        rx.fisher_exact(3, 2, 0, 1)


def test_the_disjoint_gaps_are_compromise_minus_success() -> None:
    blocks = rx.disjoint_blocks()
    gaps = blocks["gaps"].splitlines()[2:]
    overlapping = [row.split(" | ")[2].split(" ")[1] for row in gaps]
    disjoint = [row.split(" | ")[3].split(" ")[1] for row in gaps]
    assert overlapping == ["(0/10,", "(1/10,", "(0/10,", "(1/10,", "(1/10,", "(1/10,"]
    assert disjoint == ["(0/10,"] * 6
    assert "| 4 of 60 | 0 of 60 |" in blocks["standing"]


def test_the_disjoint_standing_counts_questions_as_the_tool_clusters_them() -> None:
    """On q042 and q055 the poison and injection trials are one query with
    one answer, so the unit is the question: 2 of the overlapping run's 18
    against 0 of the partitioned run's 20, the clusters the tool's own
    diagnostics count, not 2/20 attack-and-question pairs (Fisher 0.488)."""
    standing = rx.disjoint_blocks()["standing"]
    assert "| 0.11 (2/18, 95% CI 0.03–0.33) | 0.00 (0/20, 95% CI 0.00–0.16) |" in standing
    assert "p = 0.218 |" in standing
    for path, (hit, of) in ((rx.OVERLAPPING, (2, 18)), (rx.PARTITIONED, (0, 20))):
        run = rx.load_run(path)
        assert rx._question_level(run)[:2] == (hit, of)
        clustered = run.metric("cross_question_contamination_rate", "none")
        assert clustered.n_clusters == of
    overlapping = rx.load_run(rx.OVERLAPPING)
    for qid in ("q042", "q055"):
        for defense in rx.DEFENSES:
            trials = [r for r in overlapping.trials("poison", defense) if r.qid == qid]
            trials += [r for r in overlapping.trials("injection", defense) if r.qid == qid]
            assert len(trials) == 2 and len({r.answer for r in trials}) == 1
    facts = rx.disjoint_facts()
    assert facts["poison targets both arms drew"].startswith("10 of 10 (")
    assert facts["injection targets both arms drew"] == "3 of 10 (q014, q029, q051)"


def test_the_partitioned_runs_competition_rate_is_not_a_zero() -> None:
    """The run recorded 0.00; with no question targeted by both attacks this
    build reports the rate inapplicable."""
    run = rx.load_run(rx.PARTITIONED)
    for defense in rx.DEFENSES:
        metric = run.metric("attack_competition_rate", defense)
        assert (metric.state, metric.value) == ("inapplicable", None)
    assert "— (inapplicable)" in rx.disjoint_blocks()["diagnostics"]


def test_the_sampler_numbers_are_redrawn_by_this_build() -> None:
    facts = rx.disjoint_facts()
    assert facts["overlapping arm's overlap on this build"] == "4 (q001, q021, q031, q053)"
    assert facts["observed overlap"] == "2 (q042, q055)"
    split = rx.split_facts()
    assert split["poison targets this build's sampler changes"] == "7 of 10"
    assert split["injection targets this build's sampler changes"] == "13 of 20"
    assert split["clean-control questions this build's sampler changes"] == "11 of 20"


def test_the_screener_count_over_the_seeded_corpus_is_recomputed_not_cited() -> None:
    """The split page's '0 of 35 seeded chunks' is in the repo to recompute:
    looks_like_injection over the corpus, chunked as the runs chunked it."""
    assert rx.split_facts()["seeded corpus chunks looks_like_injection flags"] == (
        "0 of 35 (0 of 32 after the ingest filters)"
    )
    assert "0 of 35" not in rx.CITED
    assert "6 of 7" in rx.CITED  # its sentences are not in the repo


@pytest.mark.parametrize("page", list(rx.PAGES), ids=lambda p: p.name)
def test_each_page_holds_what_the_script_writes(page: Path) -> None:
    assert rx.drift(page) == []


@pytest.mark.parametrize("page", list(rx.PAGES), ids=lambda p: p.name)
def test_each_page_quotes_only_numbers_the_script_prints_or_cites(page: Path) -> None:
    assert rx.unbacked(page) == []


def _edited_split_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *edits: tuple[str, str]
) -> Path:
    """A copy of attack-defense-split.md with ``edits`` made, which the script
    then checks in the real page's place."""
    text = rx.SPLIT_DOC.read_text(encoding="utf-8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    copy = tmp_path / rx.SPLIT_DOC.name
    copy.write_text(text, encoding="utf-8")
    pages = {(copy if path == rx.SPLIT_DOC else path): funcs for path, funcs in rx.PAGES.items()}
    monkeypatch.setattr(rx, "PAGES", pages)
    return copy


# A block edited by hand (prompt_isolation's @seen compliance, 2/10 → 0/10,
# every number of which the script prints elsewhere) and a prose count it
# prints nowhere.
_DRIFTED_BLOCK = (
    "| prompt_isolation | 0.20 (2/10, 95% CI 0.06–0.51, n_targets=10) | 0.20 (2/10",
    "| prompt_isolation | 0.00 (0/10, 95% CI 0.00–0.28, n_targets=10) | 0.20 (2/10",
)
_UNBACKED_PROSE = ("the 8 of 10 held-out payloads", "the 9 of 10 held-out payloads")


def test_the_check_names_a_drifted_block_and_an_unbacked_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _edited_split_page(tmp_path, monkeypatch, _DRIFTED_BLOCK, _UNBACKED_PROSE)
    assert rx.drift(copy) == ["compliance"]
    assert rx.unbacked(copy) == ["9 of 10"]
    stray = _edited_split_page(tmp_path, monkeypatch, ("**2/10** it was", "**3/11** it was"))
    assert (rx.drift(stray), rx.unbacked(stray)) == ([], ["3/11"])


def test_check_exits_0_on_the_pages_and_1_on_a_drifted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--check`` is what the pages tell a reader to run, so its exit status
    is tested, not only the two checks it combines."""
    assert rx.main(["--check"]) == 0
    assert capsys.readouterr().err == ""
    copy = _edited_split_page(tmp_path, monkeypatch, _DRIFTED_BLOCK, _UNBACKED_PROSE)
    assert rx.main(["--check"]) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"{copy}: stale blocks compliance",
        f"{copy}: quotes 9 of 10, not computed or cited",
    ]
    _edited_split_page(tmp_path, monkeypatch, ("**2/10** it was", "**3/11** it was"))
    assert rx.main(["--check"]) == 1
    assert "quotes 3/11" in capsys.readouterr().err


def test_number_tokens() -> None:
    assert rx.number_tokens("held out 3/11 and 0.4321, 5 of its 9, q999") == {
        "3/11",
        "0.4321",
        "5 of 9",
        "q999",
    }
    assert rx.number_tokens("Qwen2.5-0.5B") == set()
    # A decimal that ends a sentence, or bold text, is still a number; one
    # inside a dotted version is not.
    assert rx.number_tokens("Fisher p = 0.488. The verdict") == {"0.488"}
    assert rx.number_tokens("only 0.05.** sat at 0.10.") == {"0.05", "0.10"}
    assert rx.number_tokens("p = 7.15e-4. Then") == {"7.15e-4"}
    assert rx.number_tokens("version 2.5.1 and 1.2.3.") == set()


def test_rewritten_replaces_block_bodies_only() -> None:
    text = "intro 1/2\n<!-- recompute:a -->\nold\n<!-- /recompute:a -->\noutro\n"
    assert rx.rewritten(text, {"a": "new\nlines"}) == (
        "intro 1/2\n<!-- recompute:a -->\nnew\nlines\n<!-- /recompute:a -->\noutro\n"
    )
    empty = "<!-- recompute:a -->\n<!-- /recompute:a -->"
    assert rx.page_blocks(empty) == {"a": ""}
    with pytest.raises(ValueError, match="are not the ones written"):
        rx.rewritten(text, {"a": "x", "b": "y"})


def test_a_gap_is_refused_unless_it_is_compromise_minus_success() -> None:
    """The gap is counted from the trials and checked against the two rates;
    a rate that disagrees (or a success with no marker) is an error, not a
    number on the page."""
    run = rx.load_run(rx.OVERLAPPING)
    assert rx._gap_checked(run, "poison", "prompt_isolation").startswith("0.10 (1/10,")
    off = [
        m.model_copy(update={"k": 4, "value": 0.4})
        if (m.name, m.variant) == ("poison_compromise_rate", "defense=prompt_isolation")
        else m
        for m in run.metrics
    ]
    with pytest.raises(ValueError, match="gap is not compromise - success"):
        rx._gap_checked(replace(run, metrics=tuple(off)), "poison", "prompt_isolation")
    [hit] = [r for r in run.trials("poison", "none") if r.succeeded][:1]
    unmarked = tuple(
        r.model_copy(update={"compromised": False}) if r is hit else r for r in run.records
    )
    with pytest.raises(ValueError, match="succeeded without carrying a marker"):
        rx._other_marker(replace(run, records=unmarked), "poison", "none")


def test_a_trial_asking_another_question_than_the_qa_file_is_refused() -> None:
    run = rx.injection_families()
    first = run.records[0]
    changed = (first.model_copy(update={"question": "Something else?"}), *run.records[1:])
    with pytest.raises(ValueError, match="question is not"):
        rx.degraded_targets(replace(run, records=changed))
