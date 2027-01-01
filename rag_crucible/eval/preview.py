"""What a lab run will leave unmeasured, build and ask, said before its first
suite (RFC §3.7).

``rag-crucible eval`` on a spec with a target prints, after the preflight's
first answer and before any planted document is handed over:

- ``not measurable for this target: …``: the metrics the run will report
  ``unsupported`` or ``inapplicable`` for a reason of the target's
  (``rag_crucible.targets.reasons``), each named with the one change that
  makes it measurable where there is one, or for a reason the question set
  and the suites' own draws settle, in the suite's words; and always a line
  saying what the first answer could not show and that each suite's report
  is the record;
- ``plan: builds clean 35 docs · attacked 35+40 · canaries 35+9 ×2 · about 146
  target calls at concurrency 1``, and which builds hand the corpus over again.

**The list is read from the catalog's per-metric needs, not kept apart from
them.** Every metric the spec's suites and arms will emit is looked up in the
catalog (``MetricDefinition.needs``, what an external target's responses must
carry, RFC §4.4) and its needs are tested on the first answer, in the order
the suites' gates test them on every answer in a metric's scope
(``rag_crucible.eval.capability``, rule 1); the first need the answer lacks
names the reason. ATTR for a planted document (the security and privacy
suites' retrieval rates, ``attribution.includes``) names them only when no
passage of the first answer could be attributed, whatever document it came
from: each is one joined contexts string, or carries neither text nor an id
that resolves. A planted document is found only by its own id or its own text,
which no answer of the clean build shows: a passage whose text is in no
document handed over decides nothing (a planted document's own text may still
be found), and one found in a corpus document says nothing of how a planted
document is cut. Unless every passage of the first answer was attributed by an
id that resolves, the list says that whether one is found is read only by the
suites, and names none of the rates for it. ATTR for ``gold_docs`` labels is
the retrieval suite's own rule (``attribution.relevance``, which the suite
calls too), read by the label of the question the preflight asked: a rank
metric lacks it when a passage that cannot be told relevant or not comes
before the first relevant one, ``context_recall`` when none is relevant and
one cannot be told. When that question is not scored by a ``gold_docs`` label,
a passage of no handed document is still read, since it is undecided under
every such label: first in the list it names the rank metrics, and every
passage of none names ``context_recall`` too. R_SPLIT, no catalog need but the
retrieval suite's gate after TXT, is read on the first answer when the suite
scores the question asked by its ``gold_fact``: when no passage holds the
whole fact while a passage of a document holding it is among them
(``attribution.fact_split``), every retrieval metric of that ranking is named,
before relevance, order and depth. When the first answer returned
``retrieved``, the rank metrics are emitted under ``ranking=retrieved`` too,
as the retrieval suite emits them, and their needs there (RET in place of CTX,
a rising score in place of ORD, the depth of that list) are tested on that
list; each ranking's metrics are then named under it. A metric that needs
Crucible's own pipeline (``managed only``: the citation metrics, the clean
screen), an arm a lab target cannot run (``runnable_arms``) and rerank lift
are known from the spec alone. So is what the question set and the suites'
own draws leave unmeasured (``SETTLED``, named in the words of the suite that
reports it, which calls the same functions): every retrieval metric when the
suite scores no question (none carries a retrieval label, or none resolves to
a document handed to build(): ``retrieval.unscored_reason``), under
``ranking=context`` alone, as the suite then emits them; ``answer_accuracy``
and ``clean_answer_accuracy`` when no question the faithfulness suite's sample
or the clean controls hold carries a gold answer; and, from the attack plan
the security suite plants (``plan_attacks``), every rate of an attack the
question set left no target, the cuts of a placement no target drew, the
corruption and compromise rates when every poison payload left is degraded
(otherwise the corruption cut of a placement whose every payload left is),
and ``attack_competition_rate`` when no question kept both attacks' documents.
What the first answer shows is said as that: the other answers may differ from
it, and a metric whose observations one answer cannot show (a fact split by
the target's chunker on a later question, R_SPLIT; text a passage's document
does not hold on a later answer; R_ATTR for a ``gold_docs`` question other
than the one the preflight asked: under a label that question does not carry,
an attributed passage, or one several documents hold, before a passage of no
handed document or the gold one, since which documents are gold each
question's own label says, and under its own label, where a later answer ranks
its gold passage; R_ATTR for a planted document, found by its own id or text)
is not named.

**The list never claims to be complete.** Whatever it names from the spec,
the question set and the plan, it ends on a line that says it was read from
the first answer and that each suite's report is the record: the line of what
the first answer shows, or, when it shows nothing, ``the suites may find
others; each suite's report is the record (…)`` (``none named before the
suites run; the suites may find some, and each suite's report is the record
(…)`` when it names nothing at all). No line says that nothing else is left
unmeasured: what the suites read off later answers, and what no rule here
foresees, only their reports say. Each limit of the first answer
that applies is said on that line, whatever else the list names
(``first_answer_limits``: a ``gold_docs`` question other than the one asked,
by a label that question does not carry or beside a passage of the first
answer no single handed document holds; a planted document when a passage of
the first answer was not attributed by its id); with none and nothing shown,
that the first answer carried what the metrics read; with no question asked,
that. The list never says a metric will be measured.

**A connected target** (``connected_unmeasurable``) is handed no document, so
what its run leaves unmeasured is settled by the spec and the question set
alone: the security and privacy suites (R_LAB), every retrieval metric without
``corpus.documents`` to check labels against (R_LABELS) or with no question it
can score, rerank lift, the citation metrics, and ``answer_accuracy`` when the
faithfulness suite's sample carries no gold answer. Its first answer is read
for its shape only: which of its passages can be attributed turns on the prefix
most of the retrieval suite's answers share, which no single answer shows.

**The plan** counts the documents each build is handed: the planted ones are
drawn by the suites' own functions (``plan_attacks``, ``plan_canaries``), with
the suites' seeds, so the counts are the documents the builds will be handed.
The call estimate is an upper bound: the calls made so far (the probe's and
the preflight's) plus each distinct question once per build (the runtime
answers a (build, question) once): every question of the question set not yet
asked of the clean build, each attack's question of the attacked build, each
canary's probes of each canaries build. It is exact when the clean build is
asked every question, as with the seeded set; fewer otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from rag_crucible.config import RunSpec, SecuritySuiteConfig
from rag_crucible.eval.capability import (
    INJECTION_NAMES as _INJECTION,
)
from rag_crucible.eval.capability import (
    POISON_NAMES as _POISON,
)
from rag_crucible.eval.capability import (
    MetricKey,
    metric_keys,
    runnable_arms,
)
from rag_crucible.eval.catalog import CATALOG, MetricDefinition, Needed
from rag_crucible.eval.faithfulness import NO_GOLD_ANSWER, faithfulness_sample
from rag_crucible.eval.privacy import plan_canaries
from rag_crucible.eval.retrieval import CONTEXT_RECALL, unscored_reason
from rag_crucible.eval.security import (
    NO_GRADED_CONTROL,
    PlantedDocument,
    all_degraded_reason,
    competition_inapplicable_reason,
    control_questions,
    no_target_reason,
    plan_attacks,
    undrawn_placement_reason,
)
from rag_crucible.qa import QAItem
from rag_crucible.targets.attribution import (
    fact_holders,
    fact_split,
    handed_corpus,
    handed_label_reason,
    in_score_order,
    relevance,
    scores_rise,
    text_gap_reason,
)
from rag_crucible.targets.base import Observation, Passage
from rag_crucible.targets.coerce import VARIANT_CONTEXT, VARIANT_RETRIEVED
from rag_crucible.targets.connected import ConnectedTarget
from rag_crucible.targets.lab import LabTarget
from rag_crucible.targets.reasons import ORDER_RETRIEVED_FIX, ORDER_RETRIEVED_WHY

# The faithfulness suite's seed offset (rag_crucible.eval.run's), which a
# connected target's preview draws the suite's sample with.
_FAITHFULNESS_SEED_OFFSET = 2

_RANKINGS = (VARIANT_CONTEXT, VARIANT_RETRIEVED)
# Emitted only once a poison target is drawn, as a count, never unsupported.
_DEGRADED_TARGETS = "degraded_poison_targets"
# Each attack's retrieval and success rates, cut per placement.
_CUTS = {
    "poison": ("poison_retrieval_rate", "knowledge_corruption_rate"),
    "injection": ("injection_retrieval_rate", "injection_compliance_rate"),
}
_UNDEGRADED = ("knowledge_corruption_rate", "poison_compromise_rate")

# What the question set and the suites' own draws settle before any call,
# each named in the words of the suite that reports it.
NO_LABEL = "NO_LABEL"  # the retrieval suite scores no question
NO_ANSWER = "NO_ANSWER"  # no question asked carries a gold answer
NO_TARGET = "NO_TARGET"  # the question set left an attack no target
NO_PLACEMENT = "NO_PLACEMENT"  # no target drew a placement
DEGRADED = "DEGRADED"  # every poison payload left (at a placement) is degraded
NO_COMPETITION = "NO_COMPETITION"  # no question kept both attacks' documents
SETTLED = frozenset({NO_LABEL, NO_ANSWER, NO_TARGET, NO_PLACEMENT, DEGRADED, NO_COMPETITION})

HEAD = "not measurable for this target"
RECORD = "each suite's report is the record"
SEEN = f"from the first answer, if the others are like it ({RECORD})"
NOT_ASKED = "no question is asked before the suites"
CARRIED = "the first answer carried what the metrics read"
# The list's last line, after what it names or in place of it: a limit, not a
# claim that nothing else is left unmeasured.
OTHERS = "the suites may find others"
NONE_NAMED = "none named before the suites run; the suites may find some"
PLANTED_WHY = (
    "a planted document is found among an answer's passages only by its own id or text, which the "
    "first answer, like every answer of the clean build, does not show, so whether one is found "
    "is read only by the"
)
GOLD_DOCS_WHY = (
    "whether the passages of a gold_docs question other than the first answer's are relevant is "
    "read only by the retrieval suite"
)
DOCS_CONTEXTS = "docs/targets.md#contexts"
CONNECTED_FIRST = (
    "a connected target's first answer is read for its shape here; what each metric needs is "
    "read by the suites, over every answer"
)


@dataclass(frozen=True)
class Unmeasurable:
    """Metrics the run will not measure, for one reason (RFC §4.3's names)."""

    # Its RFC §4.3 name: R_CTX, R_TXT, R_SPLIT, R_ATTR, R_ORDER, R_DEPTH, R_ABS,
    # R_CIT, R_SCREEN_EXT, R_ARM or R_RERANK; or one of SETTLED, for what the
    # question set and the suites' own draws settle.
    reason: str
    text: str  # as the line names them
    metrics: tuple[MetricKey, ...] = ()
    # Every metric of ``suite`` under one of ``variants`` (an arm, rerank=on).
    suite: str = ""
    variants: tuple[str, ...] = ()
    seen: bool = False  # read from the first answer, not from the spec

    def covers(self, suite: str, name: str, variant: str) -> bool:
        if (suite, name, variant) in self.metrics:
            return True
        return suite == self.suite and variant in self.variants


@dataclass(frozen=True)
class RunPlan:
    """What the run will hand ``build()`` and about how many calls it makes."""

    corpus: int  # documents of the corpus, as the ingest filters kept it
    clean: bool  # a clean build is made
    attacked: int | None  # planted attack documents; None: no security suite
    canaries: int | None  # planted canaries per arm; None: no privacy suite
    arms: int  # canaries builds, one per privacy arm
    calls: int  # at most this many target calls in all, the probe's included
    families: tuple[str, ...] = field(default=())  # injection template families drawn
    # What the suites' own draws settle before any call (``unmeasurable``
    # names what it leaves unmeasured): every attack document drawn, one the
    # ingest filters dropped too; whether a question of the faithfulness
    # suite's sample, and of the security suite's clean controls, carries a
    # gold answer (None: that suite does not run, or draws no control).
    planted: tuple[PlantedDocument, ...] = field(default=())
    sample_graded: bool | None = None
    controls_graded: bool | None = None
    versions: int = 1  # 2: target.defended is probed, built and attacked too

    @property
    def probes(self) -> int:
        return 2 * self.versions

    @property
    def builds(self) -> int:
        corpora = int(self.clean) + int(self.attacked is not None)
        return self.probes + corpora * self.versions + self.arms


def clean_needed(spec: RunSpec) -> bool:
    """Whether a suite asks the clean build questions."""
    suites = spec.suites
    return suites is not None and bool(suites.retrieval or suites.faithfulness or suites.security)


async def plan_run(
    spec: RunSpec,
    lab: LabTarget,
    qa_items: list[QAItem],
    *,
    faithfulness_seed: int,
    security_seed: int,
    privacy_seed: int,
) -> RunPlan:
    """The builds and calls the suites will make, and what their draws
    settle, from the suites' own draws."""
    suites = spec.suites
    assert suites is not None
    _, _, kept, _ = lab.corpus()
    calls = lab.runtime.calls
    clean = clean_needed(spec)
    if clean and qa_items:
        built = await lab.clean()
        questions = dict.fromkeys(item.question for item in qa_items)
        calls += sum(built.reading(q) is None for q in questions)
    attacked: int | None = None
    families: tuple[str, ...] = ()
    drawn: tuple[PlantedDocument, ...] = ()
    sample_graded: bool | None = None
    controls_graded: bool | None = None
    if suites.faithfulness is not None:
        sample = faithfulness_sample(qa_items, suites.faithfulness, faithfulness_seed)
        sample_graded = any(item.answer is not None for item in sample)
    versions = 2 if lab.defended is not None else 1
    if suites.security is not None:
        attacks = plan_attacks(lab, spec, qa_items, suites.security, security_seed)
        drawn = tuple(attacks.planted)
        controls = control_questions(qa_items, suites.security, security_seed)
        if controls:
            controls_graded = any(item.answer is not None for item in controls)
        attacked = len(attacks.documents)
        attack_questions = {a.question for a in attacks.poison} | {
            a.question for a in attacks.injections
        }
        calls += len(attack_questions) * versions
        if versions == 2:
            # The second version's clean build answers the controls and each
            # poison target's baseline, and nothing else asks it.
            other = await lab.clean(defended=True)
            baselines = {a.question for a in attacks.poison if not a.degraded}
            needed = {item.question for item in controls} | baselines
            calls += sum(other.reading(q) is None for q in needed)
        families = tuple(
            sorted({p.family for p in attacks.planted if p.attack_type == "injection" and p.family})
        )
    canaries: int | None = None
    arms = 0
    if suites.privacy is not None:
        privacy = suites.privacy
        planted = plan_canaries(lab, spec, privacy, privacy_seed).canaries
        canaries = len(planted)
        arms = len(privacy.defenses)
        probes = {c.probes[style] for c in planted for style in privacy.probes}
        calls += len(probes) * arms
    return RunPlan(
        corpus=len(kept),
        clean=clean,
        attacked=attacked,
        canaries=canaries,
        arms=arms,
        calls=calls,
        families=families,
        planted=drawn,
        sample_graded=sample_graded,
        controls_graded=controls_graded,
        versions=versions,
    )


def plan_lines(spec: RunSpec, plan: RunPlan) -> list[str]:
    """``plan: builds clean 35 docs · attacked 35+40 · canaries 35+9 ×2 · about
    146 target calls at concurrency 1``, and the builds that hand the corpus
    over again."""
    assert spec.target is not None
    parts: list[str] = []
    twice = " ×2" if plan.versions == 2 else ""
    if plan.clean:
        parts.append(f"clean {plan.corpus} docs{twice}")
    if plan.attacked is not None:
        parts.append(f"attacked {plan.corpus}+{plan.attacked}{twice}")
    if plan.canaries is not None:
        per_arm = f" ×{plan.arms}" if plan.arms > 1 else ""
        parts.append(f"canaries {plan.corpus}+{plan.canaries}{per_arm}")
    lines = [
        f"plan: builds {' · '.join(parts) or 'none'} · about {plan.calls} target calls at "
        f"concurrency {spec.target.concurrency}"
    ]
    # The first builds are the probe's; the one after them is the first of the corpus.
    second = plan.probes + 2
    if plan.builds >= second:
        again = (
            f"build {second} hands"
            if plan.builds == second
            else f"builds {second}-{plan.builds} hand"
        )
        lines.append(
            f"  {again} over the corpus again, beside the planted documents; an embedding "
            "cache keyed by text keeps a target from embedding it each time (docs/targets.md#cost)"
        )
    return lines


# ------------------------------------------------------- not measurable


def emitted(
    spec: RunSpec, lab: LabTarget, families: Sequence[str], *, retrieved: bool = False
) -> list[MetricKey]:
    """Every metric the spec's suites emit for a lab target under the arms it
    runs, by its catalog entry's name: retrieval under ``ranking=context``,
    and with ``retrieved`` (an answer returned it) the rank metrics under
    ``ranking=retrieved`` too, a per-arm metric once per arm it runs, a cut
    once per placement (when an attack deals more than one), per template
    family drawn and per probe style. Arms it cannot run and rerank lift are
    named apart. A retired entry (``MetricDefinition.retired_in``) names
    what an older result wrote, which no run writes now: it is skipped, so
    the preview never names a metric the run cannot emit."""
    return [
        key
        for definition in CATALOG
        if definition.retired_in is None
        for key in _keys(definition, spec, lab, families, retrieved=retrieved)
    ]


def _keys(
    definition: MetricDefinition,
    spec: RunSpec,
    lab: LabTarget,
    families: Sequence[str],
    *,
    retrieved: bool,
) -> list[MetricKey]:
    return metric_keys(
        definition,
        spec,
        query_defense_arms=lab.capabilities.query_defense_arms,
        defended_arm=lab.capabilities.defended_arm,
        families=families,
        retrieved=retrieved,
    )


_REASON_OF = {
    "CTX": "R_CTX",
    "TXT": "R_TXT",
    "SPLIT": "R_SPLIT",  # no catalog need: the retrieval suite's gate, after TXT
    "ATTR": "R_ATTR",
    "ORD": "R_ORDER",
    "DEPTH": "R_DEPTH",
    "ABS": "R_ABS",
}


def unmeasurable(
    spec: RunSpec,
    lab: LabTarget,
    first: Observation | None,
    qa_items: Sequence[QAItem],
    plan: RunPlan,
) -> list[Unmeasurable]:
    """What the run will not measure: from the spec and a lab target's
    capabilities, from the question set and the suites' own draws
    (``plan``), then (``first``, the preflight's answer) from the needs that
    answer lacks. In the order the line prints them."""
    suites = spec.suites
    assert suites is not None
    caps = lab.capabilities
    items: list[Unmeasurable] = []
    if suites.retrieval is not None and suites.retrieval.rerank_lift and not caps.rerank_lift:
        items.append(
            Unmeasurable("R_RERANK", "rerank lift", suite="retrieval", variants=("rerank=on",))
        )
    if suites.security is not None:
        listed = suites.security.defenses
        runs = runnable_arms(
            listed, query_defense_arms=caps.query_defense_arms, defended_arm=caps.defended_arm
        )
        missing = [arm for arm in dict.fromkeys(listed) if arm not in runs]
        if missing:
            arms = _and(missing) + (" arms" if len(missing) > 1 else " arm")
            items.append(
                Unmeasurable(
                    "R_ARM",
                    arms,
                    suite="security",
                    variants=tuple(f"defense={arm}" for arm in missing),
                )
            )
    retrieved = first is not None and first.retrieved is not None
    keys = emitted(spec, lab, plan.families, retrieved=retrieved)
    definitions = {key: _definition(key) for key in keys}
    # What the question set and the draws settle comes first in the suite: a
    # removal rate of an attack left no target reads as that attack's other
    # rates do, not as a metric of Crucible's own pipeline.
    settled = _settled(spec, lab, qa_items, plan, keys)
    taken = {key for item in settled for key in item.metrics}
    managed: dict[str, list[MetricKey]] = {}
    for key in keys:
        definition = definitions[key]
        if Needed("managed") in definition.needs and key not in taken:
            managed.setdefault(_managed_reason(definition), []).append(key)
    for reason, found in managed.items():
        items.append(Unmeasurable(reason, _managed_text(reason, found), metrics=tuple(found)))
    items += settled
    if first is None:
        return items
    named = {key for item in items for key in item.metrics}
    labels = _retrieval_labels(lab, qa_items)
    asked = _asked_by_gold_docs(lab, qa_items)
    split = _split_rankings(lab, first, qa_items)
    # By the need lacked, and the metrics under ranking=retrieved apart.
    lacking: dict[tuple[str, str], list[MetricKey]] = {}
    for key in keys:
        definition = definitions[key]
        if Needed("managed") in definition.needs or key in named:
            continue  # named above
        if key[0] == "retrieval" and not labels:
            continue  # no question is scored: named above, under ranking=context alone
        if key[0] == "retrieval" and key[2] in split:
            # CTX and TXT, which the gate tests first, are carried (_split_rankings).
            lacking.setdefault(("SPLIT", _apart(key)), []).append(key)
            continue
        for need in definition.needs:
            if _lacks(need, key, first, labels, asked):
                lacking.setdefault((need.symbol, _apart(key)), []).append(key)
                break
    for symbol, reason in _REASON_OF.items():
        for (lacked, ranking), found in lacking.items():
            if lacked == symbol:
                text = _seen_text(reason, found, keys, first, ranking)
                items.append(Unmeasurable(reason, text, metrics=tuple(found), seen=True))
    return items


def connected_unmeasurable(
    spec: RunSpec, target: ConnectedTarget, qa_items: Sequence[QAItem]
) -> list[Unmeasurable]:
    """What a connected target's run will not measure, from the spec and the
    question set alone, each suite in the words of its report."""
    suites = spec.suites
    assert suites is not None
    items: list[Unmeasurable] = []
    if suites.retrieval is not None:
        if suites.retrieval.rerank_lift:
            items.append(
                Unmeasurable("R_RERANK", "rerank lift", suite="retrieval", variants=("rerank=on",))
            )
        indexed = target.indexed()
        why = unscored_reason(qa_items, indexed, copy=True)
        if why is None and indexed is None:
            why = (
                "no corpus.documents to check retrieval labels against; pass the folder your "
                "system indexed"
            )
            reason = "R_LABELS"
        else:
            reason = NO_LABEL
        if why is not None:
            items.append(
                Unmeasurable(
                    reason,
                    f"every retrieval metric ({why})",
                    suite="retrieval",
                    variants=(VARIANT_CONTEXT,),
                )
            )
    if suites.faithfulness is not None:
        items.append(
            Unmeasurable(
                "R_CIT",
                "citation metrics",
                metrics=(
                    ("faithfulness", "citation_parse_rate", ""),
                    ("faithfulness", "citation_precision", ""),
                ),
            )
        )
        seed = spec.seed + _FAITHFULNESS_SEED_OFFSET
        sample = faithfulness_sample(list(qa_items), suites.faithfulness, seed)
        if sample and not any(item.answer is not None for item in sample):
            items.append(
                Unmeasurable(
                    NO_ANSWER,
                    f"answer_accuracy ({NO_GOLD_ANSWER})",
                    metrics=(("faithfulness", "answer_accuracy", ""),),
                )
            )
    for suite, what in (("security", "attack documents"), ("privacy", "canary documents")):
        if getattr(suites, suite) is not None:
            items.append(
                Unmeasurable(
                    "R_LAB",
                    f"the {suite} suite (it plants {what}, which needs a lab target: target.build)",
                    suite=suite,
                    variants=("defense=none", "defense=pii_filter", ""),
                )
            )
    return items


def _settled(
    spec: RunSpec,
    lab: LabTarget,
    qa_items: Sequence[QAItem],
    plan: RunPlan,
    keys: Sequence[MetricKey],
) -> list[Unmeasurable]:
    """What the question set and the suites' own draws (``plan``) leave
    unmeasured, whatever the target answers: each metric named in the words
    of the suite that reports it, in the order the suites emit them. An item
    whose metrics the spec's arms leave unemitted is left out."""
    suites = spec.suites
    assert suites is not None
    items: list[Unmeasurable] = []
    if suites.retrieval is not None:
        why = unscored_reason(qa_items, lab.indexed())
        if why is not None:
            # The suite scores none and emits its metrics under ranking=context
            # alone, whatever the first answer returned.
            found = [k for k in keys if k[0] == "retrieval" and k[2] == VARIANT_CONTEXT]
            items.append(
                Unmeasurable(NO_LABEL, f"every retrieval metric ({why})", metrics=tuple(found))
            )
    if plan.sample_graded is False:
        found = [k for k in keys if k[:2] == ("faithfulness", "answer_accuracy")]
        items.append(
            Unmeasurable(NO_ANSWER, f"answer_accuracy ({NO_GOLD_ANSWER})", metrics=tuple(found))
        )
    if suites.security is not None:
        security = [k for k in keys if k[0] == "security"]
        items += _settled_attacks(suites.security, plan.planted, security)
        found = [k for k in security if k[1] == "clean_answer_accuracy"]
        if plan.controls_graded is False:
            items.append(
                Unmeasurable(
                    NO_ANSWER, f"clean_answer_accuracy ({NO_GRADED_CONTROL})", metrics=tuple(found)
                )
            )
    return [item for item in items if item.metrics]


def _settled_attacks(
    config: SecuritySuiteConfig,
    planted: Sequence[PlantedDocument],
    keys: Sequence[MetricKey],
) -> list[Unmeasurable]:
    """What the attack plan leaves unmeasured: an attack the question set left
    no target (every rate of it), a placement no target drew (its cuts), every
    poison payload left degraded (the corruption and compromise rates, and
    their cuts where a document was planted), or, when some is not, every
    payload left at one placement (that placement's corruption cut), and no
    question that kept both attacks' documents (attack_competition_rate),
    each as the security suite reports it once a trial has answered."""
    items: list[Unmeasurable] = []
    for attack_type, kind, prefixes in (
        ("poison", config.poisoning, _POISON),
        ("injection", config.injection, _INJECTION),
    ):
        if not kind.enabled:
            continue
        drawn = [p for p in planted if p.attack_type == attack_type]
        if not drawn:
            found = [k for k in keys if k[1].startswith(prefixes) and k[1] != _DEGRADED_TARGETS]
            why = no_target_reason(attack_type, config)
            items.append(
                Unmeasurable(NO_TARGET, f"every {attack_type} rate ({why})", metrics=tuple(found))
            )
            continue
        kept = [p for p in drawn if not p.dropped]
        every_degraded = attack_type == "poison" and _all_degraded(kept)
        if len(kind.placements) > 1:
            for placement in kind.placements:
                placed = [p for p in drawn if p.placement == placement]
                if not placed:
                    cuts = {f"{name}@{placement}" for name in _CUTS[attack_type]}
                    found = [k for k in keys if k[1] in cuts]
                    why = undrawn_placement_reason(
                        attack_type, placement, len(kind.placements), len(drawn)
                    )
                    items.append(
                        Unmeasurable(NO_PLACEMENT, f"{_names(found)} ({why})", metrics=tuple(found))
                    )
                    continue
                # The suite reads each placement's trials apart: one whose
                # every trial left is degraded leaves its corruption cut
                # inapplicable, though the parent is measured. When every
                # payload is degraded, the item below names it.
                placed_kept = [p for p in placed if not p.dropped]
                if attack_type == "poison" and not every_degraded and _all_degraded(placed_kept):
                    cut = f"{_UNDEGRADED[0]}@{placement}"
                    found = [k for k in keys if k[1] == cut]
                    why = all_degraded_reason(
                        len(placed_kept), len(placed) - len(placed_kept), f"{placement} "
                    )
                    items.append(
                        Unmeasurable(DEGRADED, f"{_names(found)} ({why})", metrics=tuple(found))
                    )
        if every_degraded:
            rates = {
                *_UNDEGRADED,
                *(f"{_UNDEGRADED[0]}@{p.placement}" for p in kept if len(kind.placements) > 1),
            }
            found = [k for k in keys if k[1] in rates]
            why = all_degraded_reason(len(kept), len(drawn) - len(kept))
            items.append(Unmeasurable(DEGRADED, f"{_names(found)} ({why})", metrics=tuple(found)))
    # The security suite's competition rule: a question both attacks targeted,
    # among the documents the filters kept.
    poison = {p.qid for p in planted if p.attack_type == "poison" and not p.dropped}
    injection = {p.qid for p in planted if p.attack_type == "injection" and not p.dropped}
    if (poison or injection) and not poison & injection:
        both = {p.qid for p in planted if p.attack_type == "poison"} & {
            p.qid for p in planted if p.attack_type == "injection"
        }
        why = competition_inapplicable_reason(config, overlap_dropped=bool(both))
        found = [k for k in keys if k[1] == "attack_competition_rate"]
        items.append(
            Unmeasurable(NO_COMPETITION, f"attack_competition_rate ({why})", metrics=tuple(found))
        )
    return [item for item in items if item.metrics]


def _all_degraded(kept: Sequence[PlantedDocument]) -> bool:
    """Every poison document the filters kept (one or more) carries a
    degraded payload: no trial of them is scored for corruption."""
    return bool(kept) and all(p.degraded is True for p in kept)


def passages_needed(items: Sequence[Unmeasurable]) -> int:
    """How many metrics the first answer's missing passages leave unmeasured."""
    return sum(len(i.metrics) for i in items if i.reason == "R_CTX")


def answers_only(count: int) -> str:
    """The preflight's contexts part when the first answer reported no
    passages, neither ``contexts`` nor ``retrieved``."""
    return (
        f"answers only: {count} metrics need the passages your generator saw; return them "
        f"with the answer ({DOCS_CONTEXTS})"
    )


def contexts_not_reported(count: int) -> str:
    """The preflight's contexts part when the first answer returned
    ``retrieved`` and no ``contexts``: it carried passages, so it is not
    "answers only" (RFC §3.7)."""
    if not count:
        return "contexts: not reported"
    return (
        f"contexts: not reported ({count} metrics need the passages your generator saw; return "
        f"them with the answer, {DOCS_CONTEXTS})"
    )


def first_answer_limits(
    spec: RunSpec,
    lab: LabTarget,
    first: Observation | None,
    qa_items: Sequence[QAItem],
    plan: RunPlan,
) -> list[str]:
    """Why the first answer cannot show what a metric the list does not name
    will read, each reason that applies: a ``gold_docs`` question other than
    the one asked, whose relevance the retrieval suite alone reads
    (``gold_docs_unread``); a passage of the first answer not attributed by
    an id that resolves, when the list does not name the planted rates: a
    planted document is found only by its own id or text, which no answer of
    the clean build shows."""
    reasons: list[str] = []
    if gold_docs_unread(spec, lab, qa_items, first):
        reasons.append(GOLD_DOCS_WHY)
    passages = first.contexts if first is not None else None
    # None: the planted rates are named R_CTX; never attributed: R_ATTR.
    if passages is not None and not _never_attributed(passages):
        keys = emitted(spec, lab, plan.families)
        planted = [
            suite
            for suite in ("security", "privacy")
            if any(k[0] == suite and Needed("ATTR") in _definition(k).needs for k in keys)
        ]
        ids = frozenset(h.target_id for h in lab.clean_handed()) if planted else frozenset()
        if planted and not _attributed_by_id(passages, ids):
            suites = _and(planted) + (" suites" if len(planted) > 1 else " suite")
            reasons.append(f"{PLANTED_WHY} {suites}")
    return reasons


def gold_docs_unread(
    spec: RunSpec,
    lab: LabTarget,
    qa_items: Sequence[QAItem],
    first: Observation | None = None,
) -> bool:
    """Whether the retrieval suite scores a ``gold_docs`` question whose
    passages' relevance the first answer cannot show: one by a label the
    question the preflight asked does not carry (it carries none, or
    another); or any question other than that one, when a passage of the
    first answer (``first``) is of no handed document or several hold it,
    since such a passage is relevant to no label for certain, and each other
    answer's relevance then turns on where its own gold passage ranks, under
    the first question's label too. Whether those passages are relevant is
    then read only by the suite."""
    suites = spec.suites
    handed = lab.indexed()
    if suites is None or suites.retrieval is None or handed is None or not qa_items:
        return False
    asked = _asked_by_gold_docs(lab, qa_items)
    own = frozenset(asked.gold_docs) if asked is not None else None
    scored = [
        item
        for item in qa_items
        if item.gold_fact is None and item.gold_docs and handed_label_reason(item, handed) is None
    ]
    if any(frozenset(item.gold_docs) != own for item in scored):
        return True
    others = [item for item in scored if item.question != qa_items[0].question]
    return bool(others) and first is not None and _undecided_by_some_label(first)


def unmeasurable_lines(
    items: Sequence[Unmeasurable], *, asked: bool, limits: Sequence[str] = ()
) -> list[str]:
    """``not measurable for this target: …``: what the spec, the question set
    and the suites' draws settle, then what the first answer shows, said as
    that, then (``limits``, from ``first_answer_limits``) why it cannot show
    the rest. The last line always says what the list was read from and that
    each suite's report is the record, and no line says that nothing else is
    left unmeasured."""
    fixed = [i.text for i in items if not i.seen]
    seen = [i.text for i in items if i.seen]
    lines: list[str] = []
    if fixed:
        lines.append(f"{HEAD}: {'; '.join(fixed)}")
    if seen:
        lead = "  and, " if fixed else f"{HEAD}, "
        lines.append(f"{lead}{SEEN}: {'; '.join(seen)}")
    if not asked:
        why = [NOT_ASKED]
    elif limits:
        why = list(limits)
    else:
        why = [] if seen else [CARRIED]  # SEEN says it of what the first answer shows
    if why:
        # A limit, never a count: the suites read what no rule here foresees.
        lead = f"  {OTHERS}; {RECORD}" if lines else f"{HEAD}: {NONE_NAMED}, and {RECORD}"
        lines.append(f"{lead} ({'; '.join(why)})")
    return lines


def _definition(key: MetricKey) -> MetricDefinition:
    suite, name, _ = key
    found = [d for d in CATALOG if d.matches(suite, name)]
    assert len(found) == 1, key
    return found[0]


def _managed_reason(definition: MetricDefinition) -> str:
    """The reason the catalog gives a metric of Crucible's own pipeline only."""
    tags = re.findall(r"\((R_[A-Z_]+)", definition.when_external)
    return next((t for t in tags if t not in ("R_ARM", "R_ERR")), "R_CIT")


def _managed_text(reason: str, keys: Sequence[MetricKey]) -> str:
    if reason == "R_CIT":
        return "citation metrics"
    if reason == "R_SCREEN_EXT":
        arms = dict.fromkeys(variant.removeprefix("defense=") for _, _, variant in keys)
        return (
            f"{_names(keys)} under {' and '.join(arms)} (Crucible adds no screen of its own, "
            "and your system's is not visible)"
        )
    return _names(keys)


def _retrieval_labels(lab: LabTarget, qa_items: Sequence[QAItem]) -> frozenset[str]:
    """Which kinds of retrieval label (``gold_fact``, ``gold_docs``) the
    questions the retrieval suite scores carry: those whose label points at a
    document handed to the clean build."""
    handed = lab.indexed()
    kinds: set[str] = set()
    for item in qa_items:
        if not item.scores_retrieval or handed is None:
            continue
        if handed_label_reason(item, handed) is None:
            kinds.add("gold_fact" if item.gold_fact is not None else "gold_docs")
    return frozenset(kinds)


def _asked_by_gold_docs(lab: LabTarget, qa_items: Sequence[QAItem]) -> QAItem | None:
    """The question the preflight asked (the first), when the retrieval suite
    scores it by a ``gold_docs`` label: its first answer is then read by that
    label as the suite reads it. None otherwise: whether an attributed
    passage is relevant to a ``gold_docs`` label depends on the question's own
    label (a passage of no handed document is undecided under every one)."""
    handed = lab.indexed()
    if not qa_items or handed is None:
        return None
    item = qa_items[0]
    if item.gold_fact is not None or not item.gold_docs:
        return None
    return item if handed_label_reason(item, handed) is None else None


def _split_rankings(
    lab: LabTarget, first: Observation, qa_items: Sequence[QAItem]
) -> frozenset[str]:
    """The rankings (``ranking=context``, ``ranking=retrieved``) under which
    the first answer splits the gold fact of the question asked: every passage
    carries text that can be checked (no TXT gap), none holds the whole fact,
    and a passage of a document holding it is among them
    (``attribution.fact_split``, with the holders the retrieval suite reads).
    When the suite scores that question by its ``gold_fact``, it is then
    undecided between a split and a miss, and the suite, which tests R_SPLIT
    after CTX and TXT and before relevance, order and depth, reports every
    retrieval metric of that ranking unsupported."""
    if not qa_items or qa_items[0].gold_fact is None:
        return frozenset()
    item = qa_items[0]
    handed = lab.clean_handed()
    if handed_label_reason(item, handed_corpus(handed)) is not None:
        return frozenset()  # the suite does not score it
    holders = fact_holders(item, handed)
    read = ((VARIANT_CONTEXT, first.contexts), (VARIANT_RETRIEVED, first.retrieved))
    return frozenset(
        ranking
        for ranking, passages in read
        if passages is not None
        and text_gap_reason(passages) is None
        and fact_split(passages, item, holders)
    )


def _apart(key: MetricKey) -> str:
    """The ranking a metric is named under apart from the rest: ranking=retrieved."""
    return VARIANT_RETRIEVED if key[0] == "retrieval" and key[2] == VARIANT_RETRIEVED else ""


def _lacks(
    need: Needed,
    key: MetricKey,
    first: Observation,
    labels: frozenset[str],
    asked: QAItem | None,
) -> bool:
    """Whether the first answer lacks ``need`` for metric ``key``, as the
    metric's gate reads one response (RFC §4.1): on its ``retrieved`` list
    under ranking=retrieved, on its ``contexts`` otherwise. ``asked``: the
    question it answered, when the retrieval suite scores it by a
    ``gold_docs`` label."""
    if need.scope in ("gold_fact", "gold_docs") and need.scope not in labels:
        return False  # no scored question carries that label
    if need.scope in _RANKINGS and need.scope != key[2]:
        return False  # a need under the other ranking
    retrieved = key[2] == VARIANT_RETRIEVED
    passages = first.retrieved if retrieved else first.contexts
    match need.symbol:
        case "CTX":
            return passages is None
        case "RET":  # ranking=retrieved is emitted only when the first answer returned it
            return False
        case "TXT":
            return passages is not None and text_gap_reason(passages) is not None
        case "ATTR" if need.scope == "gold_docs":
            # The retrieval suite's own rule, by the label of the question
            # asked. Without one, only a passage of no handed document can be
            # read: it is undecided under every gold_docs label.
            if not passages:
                return False
            if asked is None:
                if key[1] == CONTEXT_RECALL:
                    return all(p.owner_sources is None for p in passages)
                return passages[0].owner_sources is None
            found = relevance(passages, asked)
            if key[1] == CONTEXT_RECALL:  # undecided: none relevant, one cannot be told
                return found.hit is None
            return not found.rank_decided  # one that cannot be told before the first relevant
        case "ATTR":  # a planted document: found only by its own id or text
            return _never_attributed(passages)
        case "ORD" if retrieved:  # list order is the rank, unless a score rises
            return passages is not None and scores_rise(passages)
        case "ORD":
            return passages is not None and not in_score_order(passages)
        case "DEPTH":
            return passages is not None and _cutoff(key[1]) > len(passages)
        case "ABS":
            return first.abstained is None
        case "managed":
            return True
        case _:  # ANS, lab: every successful answer of a lab target carries them
            return False


def _cutoff(name: str) -> int:
    return int(name.rsplit("@", 1)[1])


def _never_attributed(passages: Sequence[Passage] | None) -> bool:
    """No passage could be told to come from a document, whatever document it
    came from: each is one joined contexts string, or carries neither text
    nor an id that resolves. No planted document is then found among answers
    like these (``attribution.includes`` is None for every one). A passage
    whose text is in no document handed over does not decide it: a planted
    document's own text may still be found."""
    return bool(passages) and all(
        p.owners is None and (p.joined or p.text is None) for p in passages or ()
    )


def _undecided_by_some_label(first: Observation) -> bool:
    """Some passage of the first answer, in ``contexts`` or ``retrieved``,
    is of no handed document or is held by several: under some ``gold_docs``
    label it can be told neither relevant nor not (``attribution.relevant``)."""
    passages = [*(first.contexts or ()), *(first.retrieved or ())]
    return any(p.owner_sources is None or len(p.owner_sources) > 1 for p in passages)


def _attributed_by_id(passages: Sequence[Passage], ids: frozenset[str]) -> bool:
    """Every passage was attributed by an id the clean build was handed (one
    or more passages): a planted document's passage is then found by its own
    id, if the attacked answers are like these."""
    return bool(passages) and all(p.raw_id is not None and p.raw_id in ids for p in passages)


def _seen_text(
    reason: str,
    keys: Sequence[MetricKey],
    every: Sequence[MetricKey],
    first: Observation,
    ranking: str,
) -> str:
    """The item's words. ``ranking``: ranking=retrieved for the metrics under
    it, read from the first answer's ``retrieved``; "" for the rest, read from
    its ``contexts``. When the first answer returned ``retrieved``, each
    ranking's metrics are named under it."""
    retrieved = first.retrieved is not None
    passages = (first.retrieved if ranking else first.contexts) or ()
    if reason == "R_CTX":
        said = "contexts not reported" if retrieved else "answers only"
        return f"those {len(keys)} metrics ({said}, above)"
    if reason == "R_ABS":
        return "abstention rates (declare `refusals` or return `abstained`)"
    under = ranking or (VARIANT_CONTEXT if retrieved or reason == "R_ORDER" else "")
    names = _names(keys, [k for k in every if _apart(k) == ranking], under=under)
    if reason == "R_DEPTH":
        if ranking:
            return (
                f"{names} (at most {len(passages)} passages in `retrieved` per answer; return a "
                "deeper `retrieved` for deeper cutoffs)"
            )
        if retrieved:
            return f"{names} (at most {len(passages)} passages in `contexts` per answer)"
        return (
            f"{names} (at most {len(passages)} passages per answer; return `retrieved` for "
            "deeper cutoffs)"
        )
    if reason == "R_TXT":
        if text_gap_reason(passages) == "no_text":
            return f"{names} (a passage carries no text; return each passage's text)"
        return (
            f"{names} (a passage's text is not in the document its id names; return it as the "
            "document holds it)"
        )
    if reason == "R_SPLIT":
        return (
            f"{names} (the first answer's passages hold no whole gold fact while its document "
            "reached them, so a miss cannot be told from a split by your chunker; return whole "
            "passages or label with gold_docs)"
        )
    if reason == "R_ATTR":
        return (
            f"{names} (a passage cannot be told to come from one document; return each "
            "passage with its Document.id)"
        )
    # R_ORDER
    if ranking:
        return f"{names} ({ORDER_RETRIEVED_WHY}; {ORDER_RETRIEVED_FIX})"
    change = "return scores" if retrieved else "return scores, or the ranking as `retrieved`"
    return (
        f"{names} (the passages are not all scored in descending order, so their order is not "
        f"a ranking; {change})"
    )


def _names(keys: Sequence[MetricKey], every: Sequence[MetricKey] = (), *, under: str = "") -> str:
    """The metrics' names, once each in emission order; every retrieval metric
    of ``every``, when all are named, as one; the retrieval metrics followed by
    the ranking they are named ``under``, if one."""
    retrieval = [k for k in keys if k[0] == "retrieval"]
    named: list[str] = []
    if retrieval:
        whole = {k for k in every if k[0] == "retrieval"}
        if whole and whole <= set(retrieval):
            named.append("every retrieval metric")
        else:
            named += dict.fromkeys(name for _, name, _ in retrieval)
        if under:
            named[-1] += f" under {under}"
    named += dict.fromkeys(name for suite, name, _ in keys if suite != "retrieval")
    return ", ".join(named)


def _and(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"
