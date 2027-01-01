"""Every page of numbers measured before the payload tells were removed says so
(the A2 design's "measured with payload v1" line).

A2's payload tells change the documents a run plants (``injection-v2`` on) and
its canaries (``canary-v2``), so a security or privacy number measured before is
not comparable with one measured after, and none of the committed runs is re-run
in place. Each page that publishes them
says so, outside every block ``scripts/recompute_experiments.py`` writes, so
the script neither rewrites the line nor reads it, and ``--check`` is
unaffected (A2 design §6). On a page whose every number sits in a block
(``BLOCKS_ONLY``) the line holds no digit, so the script's loose-number
check passes too.

The four runs of 0.4.1 were measured after. Their page (``SINCE``) does not
carry the line, and neither does the README, which quotes those runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts import recompute_experiments as rx

REPO_ROOT = Path(__file__).resolve().parents[2]
# Digit-free: defense-comparison.md holds no digit outside its blocks.
LINE = "**Measured before the payload tells were removed.**"
# What the line says the committed runs planted for canaries: only the
# API-key and email secrets held `canary` (`sk-canary-…`,
# `canary…@example-corp.test`); a phone secret is a `+1-555-…` number, as it
# has been since the canary generators were written. Digit-free too.
CANARY_CLAUSE = "every API-key and email canary secret held the word `canary`"
# What the line says the committed runs planted for poison: every committed
# run's poison documents came from a fixed sentence of the generator's that
# repeated the question ("In response to {question}, the verified value is
# {value}." from the attack library's first commit, then poison-v1's claims
# and closings), all under echo or before placements existed. Digit-free.
POISON_CLAUSE = (
    "every poison document stated its false value in a sentence of the generator's own "
    "that repeated its question"
)
# What the line says code since plants for canaries: since canary-v2 a
# canary's secret no longer holds canary-v1's tells (``sk-canary-01…``), so a
# fresh run's privacy numbers need not reproduce the committed ones either.
# Digit-free.
SINCE_CANARY_CLAUSE = "the word `canary`, an `sk-` prefix or the canary's index"
# And what still screens a canary: an email's reserved domain and a phone's
# reserved block, each in every canary of its kind and no shipped page
# (docs/threat-model.md's table). Digit-free.
STILL_CANARY_CLAUSE = (
    "an email canary's address still sits at a reserved `example` domain and a phone "
    "canary's number in the block reserved for fiction"
)
# What the line said before: the secrets hold the generator's `example` and
# `555-01`, and every document its fixed sentence, so it was not so.
OVERSTATED = "no word, prefix or index of the generator's"
NEED_NOT_REPRODUCE = "security and privacy numbers need not reproduce these"
README = REPO_ROOT / "README.md"
RESULTS = REPO_ROOT / "docs" / "results.md"
# The page of the runs measured since, and the results page's entry for them.
SINCE = REPO_ROOT / "docs" / "experiments" / "what-each-defense-did.md"
SINCE_BLOCK = "released-defenses"
PAGES = (
    RESULTS,
    *sorted(p for p in (REPO_ROOT / "docs" / "experiments").glob("*.md") if p != SINCE),
)
_BLOCK_RE = re.compile(r"<!-- recompute:(\S+) -->.*?<!-- /recompute:\1 -->", re.DOTALL)


def test_the_pages_are_the_results_page_and_every_experiment_page_but_the_newest() -> None:
    assert [p.name for p in PAGES] == [
        "results.md",
        "answer-integrity.md",
        "attack-defense-split.md",
        "defense-comparison.md",
        "disjoint-targets.md",
    ]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_is_on_the_page_once_and_outside_every_recompute_block(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    assert text.count(LINE) == 1, page.name
    blocks = [m.group(0) for m in _BLOCK_RE.finditer(text)]
    assert not [b for b in blocks if LINE in b], page.name
    # Before the page's first number block, so it is read before them, and after
    # the one block it is not about.
    if page == RESULTS:
        newest = blocks.pop(0)
        assert newest.startswith(f"<!-- recompute:{SINCE_BLOCK} -->")
        assert text.index(newest) < text.index(LINE)
    if blocks:
        assert text.index(LINE) < text.index(blocks[0]), page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_says_which_canary_secrets_held_canary(page: Path) -> None:
    """Not every canary secret: a phone canary's never held the word."""
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert text.count(CANARY_CLAUSE) == 1, page.name
    assert "every canary secret" not in text, page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_says_a_fresh_runs_canaries_differ_and_its_privacy_numbers_too(
    page: Path,
) -> None:
    """canary-v2 changes every canary a run plants, so the privacy numbers on the
    page are no more reproducible than the security ones."""
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert text.count(SINCE_CANARY_CLAUSE) == 1, page.name
    assert text.count(NEED_NOT_REPRODUCE) == 1, page.name
    assert "its security numbers need not reproduce" not in text, page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_says_what_still_screens_a_canary(page: Path) -> None:
    """canary-v2 removed canary-v1's tells, not every tell: an email canary's
    address is at a reserved domain and a phone canary's number in the block
    reserved for fiction, each in every canary of its kind and no shipped page,
    so the line says so and no longer says a secret holds nothing of the
    generator's."""
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert text.count(STILL_CANARY_CLAUSE) == 1, page.name
    assert OVERSTATED not in text, page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_says_how_the_committed_runs_poison_documents_were_written(page: Path) -> None:
    """poison-v2 writes a poison document in the corpus's sentences; every
    committed run's were the generator's own."""
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert text.count(POISON_CLAUSE) == 1, page.name


def test_every_committed_run_planted_its_poison_under_echo_or_before_placements() -> None:
    """The premise of the poison clause's "repeated its question": no
    committed run dealt a placement but ``echo``."""
    for path in sorted((REPO_ROOT / "results").rglob("results.json")):
        suites = json.loads(path.read_text(encoding="utf-8"))["spec"].get("suites") or {}
        poisoning = (suites.get("security") or {}).get("poisoning") or {}
        assert poisoning.get("placements") in (None, ["echo"]), path


def test_the_results_page_names_the_only_runs_that_record_their_commit() -> None:
    """A run's result names its commit only from the tool manifest on: the two
    defense-comparison runs do; the other committed runs predate it and name
    none, so the results page says which do instead of "each run names its
    commit"."""
    recorded = []
    for path in sorted((REPO_ROOT / "results").rglob("results.json")):
        tool = json.loads(path.read_text(encoding="utf-8")).get("tool")
        if tool and tool.get("commit"):
            recorded.append((path.relative_to(REPO_ROOT / "results").parts[0], tool["commit"][:7]))
    assert recorded == [("defense-comparison", "6a240e5")] * 2
    text = " ".join(RESULTS.read_text(encoding="utf-8").split())
    assert "each run names its commit" not in text
    assert (
        "Only the two runs under `results/defense-comparison/` record the commit they ran on "
        "(`6a240e5`)" in text
    )


def test_what_was_measured_since_does_not_say_it_was_measured_before() -> None:
    """The README's table is of the runs measured since, so it links their page
    and not the line; that page sends a reader to the older one, which has it."""
    readme = README.read_text(encoding="utf-8")
    section = readme.split("\n## Measured results\n", 1)[1].split("\n## ", 1)[0]
    assert "](docs/experiments/what-each-defense-did.md)" in section
    page = SINCE.read_text(encoding="utf-8")
    assert "](defense-comparison.md)" in page
    assert LINE not in readme
    assert LINE not in page


def test_the_runs_measured_since_planted_the_rewritten_documents() -> None:
    """The premise of leaving the line out: what those runs planted is the
    payload versions that came after the tells were removed."""
    for path in rx.RELEASE_RUNS.values():
        tool = json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))["tool"]
        assert tool["payload_versions"] == {
            "poison": "poison-v2",
            "injection": "injection-v2",
            "canary": "canary-v2",
        }, path
