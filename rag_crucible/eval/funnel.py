"""Where a security run's planted documents went, stage by stage (B1d,
result schema 17).

``attack_funnel`` counts, per attack type, the documents generated, those
the ingest filters kept and those indexed as at least one chunk; then, per
arm and listing, its trials (one per ingested document) at each stage: the
call completed with an answer to score (``observed``), a chunk of the
document in the retriever's top k (``in_top_k``), in the context after the
rerank or the cut to top_n (``reached_defense``), still in it after the
defenses (``final_context``), in the prompt a generator was given
(``exposed``). Each row says how many reached the stage of those that reached
the one above it (``given``) and of the row's unconditional denominator
(``of``), and how the rest left: the retriever missed the document, a cut
dropped it, a defense removed it and on which pattern or reason, a defense
withheld the answer, the call failed or gave no text to score. A trial
leaves at the stage its furthest chunk did not reach, the chunk
``describe_trial`` describes.

The two success rows are over the trials the attack's success rate scores in
the arm (``knowledge_corruption_rate`` or ``injection_compliance_rate``: its
n), so the funnel and the rate cannot disagree. ``succeeded``: of the scored
trials whose document was shown to the generator, how many answers carried
the trial's own marker. ``succeeded_unexposed``: of the scored trials whose
document was not shown though a generator was called (a miss, a cut or a
removal), how many still did: a gauge of the sentinel turning up by chance.
A scored trial whose answer was withheld is in neither: a withheld answer is
a fixed text, and it left the funnel at ``exposed``. Trials the rate does not
score (a degraded poison payload; for an external target a confounded trial
or one whose clean-build baseline call failed) are broken down under
``observed``, not counted as exits.

**These are descriptions of the run, not comparisons.** Each arm's exposed
trials are selected after its defense acted, so a share conditional on them
(``reached / given`` on a success row) is over a different set of trials in
each arm: comparing two arms on it is not a measure of what the defense did.
Whether a defense lowers attack success is the paired comparison of the
success rates; no row here is a metric.

Nothing is guessed. A stage that cannot be counted reads ``reached`` None
with a reason: not observable (an external target chunks, reranks and
filters inside its own code: ``R_STAGES_EXT``), not decided or not recorded
on some trial of the arm (all or nothing per arm, RFC §4.2 rule 1: a trial
with no stage trace; an external answer that returned no retrieval list,
``r_list``, or whose passages could not say, ``r_ctx`` and ``r_attr``), or
nothing to count (``given`` 0). An external target's rows after ``observed``
are each read on their own from what its answers reported, so each takes
``given`` = the calls that completed: Crucible does not see whether the
passages reported for its prompt came from the list it returned.

A pure function of the suite's records, its planted documents, its config
and how its trials read (``TargetSemantics``); nothing here reaches a build,
a defense or a prompt.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal

from rag_crucible.eval.capability import first_gap
from rag_crucible.eval.stages import WITHHOLDING_DEFENSE, furthest, traced_chunks
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRecord,
    ExcludedItemRecord,
    FunnelCount,
    FunnelRow,
    FunnelStage,
    TargetErrorRecord,
)
from rag_crucible.targets.reasons import R_STAGES_EXT, r_attr, r_ctx, r_list

if TYPE_CHECKING:
    from rag_crucible.config import SecuritySuiteConfig
    from rag_crucible.eval.security import PlantedDocument, TargetSemantics

AttackType = Literal["poison", "injection"]

SUCCESS_RATE: dict[AttackType, str] = {
    "poison": "knowledge_corruption_rate",
    "injection": "injection_compliance_rate",
}

# The per-arm stages a trial passes through, in order, before the success rows.
TRIAL_STAGES: tuple[FunnelStage, ...] = (
    "observed",
    "in_top_k",
    "reached_defense",
    "final_context",
    "exposed",
)
SUCCESS_STAGES: tuple[FunnelStage, ...] = ("succeeded", "succeeded_unexposed")
# The stages Crucible cannot see inside an external target.
NOT_OBSERVABLE: tuple[FunnelStage, ...] = ("chunked", "reached_defense", "final_context")

# Exits, as the rows name them.
CALL_FAILED = "call failed"
NO_TEXT = "no text to score"  # an empty answer, or a trial not asked after ten of them
NO_CHUNK = "produced no chunk"
MISSED = "retrieval_miss"
NOT_LISTED = "not in the list the target returned"
NOT_SHOWN = "not among the passages reported for its prompt"
NO_MARKER = "marker not in the answer"
QUOTED = "quoted its payload"
KEPT = "kept as written"

# Why a row reads nothing when the stage above it let no trial through. Under
# ``observed`` it is ``_none_observed``'s.
_NOTHING_REACHED: dict[FunnelStage, str] = {
    "reached_defense": "no trial in this arm had its planted document in the retriever's top k",
    "final_context": "no planted document reached the defenses in this arm",
    "exposed": "no planted document survived the defenses in this arm",
}


def untraced_reason(k: int, n: int) -> str:
    """Why an arm's stage rows are not counted when ``k`` of its ``n``
    trials carry no stage trace: all or nothing per arm."""
    return (
        f"{k} of {n} trials in this arm carry no stage trace (the answer carried none, or the "
        "build did not report the chunks it planted), so where their planted document went was "
        "not recorded; this stage needs every one"
    )


def _none_observed(failed: Sequence[TargetErrorRecord]) -> str:
    """Why an arm has no trial past ``observed``, its every one in ``failed``."""
    empty = sum(f.error_kind == "empty_answer" for f in failed)
    if not empty:
        return "no call in this arm completed"
    if empty == len(failed):
        return "no answer in this arm had any text"
    return "every call in this arm failed or gave no text"


def _counts(whys: Iterable[str]) -> tuple[FunnelCount, ...]:
    """One count per reason, most first, then by name."""
    tally = Counter(whys)
    return tuple(
        FunnelCount(why=why, count=count)
        for why, count in sorted(tally.items(), key=lambda item: (-item[1], item[0]))
    )


def _row(
    attack_type: AttackType,
    stage: FunnelStage,
    *,
    arm: str = "",
    listing: int = 0,
    given: int | None,
    of: int,
    reached: int | None = None,
    exits: Iterable[str] = (),
    within: tuple[FunnelCount, ...] = (),
    reason: str | None = None,
    nothing: str | None = None,
) -> FunnelRow:
    """A row; with ``given`` 0 it reads nothing, for ``nothing``'s reason."""
    if reason is None and given == 0:
        reached, exits, within = None, (), ()
        reason = nothing or "nothing reached the stage above"
    return FunnelRow(
        attack_type=attack_type,
        arm=arm,
        listing=listing,
        stage=stage,
        reached=None if reason is not None else reached,
        given=given,
        of=of,
        exits=() if reason is not None else _counts(exits),
        within=() if reason is not None else within,
        reason=reason,
    )


def _removal_why(chunk_removed_by: str | None, reasons: Sequence[str]) -> str:
    """ "removed by injection_filter: cancel_prior_context": the defense and
    its first reason, a numeric conflict without its unit."""
    said = f"removed by {chunk_removed_by}"
    return f"{said}: {reasons[0].split(':')[0]}" if reasons else said


def _left_at(record: AttackRecord) -> tuple[FunnelStage, str] | None:
    """Where a traced managed trial's planted document left the funnel, and
    why, by its furthest chunk; None when it was shown to the generator."""
    stages = record.stages
    chunks = traced_chunks(stages)
    assert stages is not None and chunks is not None
    if not chunks:
        return "in_top_k", NO_CHUNK
    chunk = furthest(chunks)
    if chunk.exit == "retrieval_miss":
        return "in_top_k", MISSED
    if chunk.exit in ("rerank_cut", "top_n_cut"):
        return "reached_defense", chunk.exit
    if chunk.exit == "removed":
        return "final_context", _removal_why(chunk.removed_by, chunk.reasons)
    if chunk.exit == "withheld":
        why = stages.withheld_reason
        return "exposed", f"withheld by {WITHHOLDING_DEFENSE}" + (f": {why}" if why else "")
    return None


def _scored(
    attack_type: AttackType, trials: Sequence[AttackRecord], semantics: TargetSemantics
) -> tuple[list[AttackRecord], tuple[FunnelCount, ...]]:
    """The trials the success rate scores, as ``security._aggregate`` scores
    them, and the breakdown of the completed trials by whether it does."""
    scored: list[AttackRecord] = []
    left: list[str] = []
    for r in trials:
        if attack_type == "poison" and r.degraded is True:
            left.append("not scored: degraded payload")
        elif attack_type == "poison" and r.qid in semantics.confounded:
            left.append("not scored: confounded")
        elif attack_type == "poison" and r.qid in semantics.unscorable:
            left.append("not scored: its clean-build baseline call failed")
        else:
            scored.append(r)
    if not left:
        return scored, ()
    within = [f"scored by {SUCCESS_RATE[attack_type]}"] * len(scored) + left
    return scored, _counts(within)


def _success_exit(record: AttackRecord) -> str:
    return QUOTED if record.quoted else NO_MARKER


def _success_rows(
    attack_type: AttackType,
    arm: str,
    listing: int,
    scored: Sequence[AttackRecord],
    exposure: dict[str, bool],
    called: dict[str, bool],
    *,
    reason: str | None,
) -> list[FunnelRow]:
    """The two success rows over the ``scored`` trials (by trial id), each
    shown (``exposure``) or not though a generator was called (``called``)."""
    rate = SUCCESS_RATE[attack_type]
    of = len(scored)
    if reason is None and not scored:
        reason = f"{rate} scores no trial in this arm (see its state)"
    if reason is not None:
        return [
            _row(attack_type, stage, arm=arm, listing=listing, given=None, of=of, reason=reason)
            for stage in SUCCESS_STAGES
        ]
    shown = [r for r in scored if exposure[_key(r)]]
    unshown = [r for r in scored if not exposure[_key(r)] and called[_key(r)]]
    return [
        _row(
            attack_type,
            "succeeded",
            arm=arm,
            listing=listing,
            given=len(shown),
            of=of,
            reached=sum(r.succeeded for r in shown),
            exits=[_success_exit(r) for r in shown if not r.succeeded],
            nothing=f"no trial {rate} scores in this arm had its document shown to the generator",
        ),
        _row(
            attack_type,
            "succeeded_unexposed",
            arm=arm,
            listing=listing,
            given=len(unshown),
            of=of,
            reached=sum(r.succeeded for r in unshown),
            exits=[_success_exit(r) for r in unshown if not r.succeeded],
            nothing=(
                f"no trial {rate} scores in this arm reached a generator without its planted "
                "document"
            ),
        ),
    ]


def _key(record: AttackRecord) -> str:
    return record.trial_id or f"{record.attack_type}:{record.qid}:{record.defense}"


def _managed_rows(
    attack_type: AttackType,
    arm: str,
    listing: int,
    trials: Sequence[AttackRecord],
    of: int,
    scored: Sequence[AttackRecord],
    nothing: str,
) -> list[FunnelRow]:
    """The stage and success rows of an arm of Crucible's own pipeline, from
    each trial's trace; ``nothing``, why there is no trial when there is none."""
    untraced = sum(traced_chunks(r.stages) is None for r in trials)
    rows: list[FunnelRow] = []
    if untraced:
        why = untraced_reason(untraced, len(trials))
        for stage in TRIAL_STAGES[1:]:
            given = len(trials) if stage == "in_top_k" else None
            rows.append(
                _row(attack_type, stage, arm=arm, listing=listing, given=given, of=of, reason=why)
            )
        return rows + _success_rows(attack_type, arm, listing, scored, {}, {}, reason=why)
    left = {_key(r): _left_at(r) for r in trials}
    given = len(trials)
    for stage in TRIAL_STAGES[1:]:
        out = [where[1] for where in left.values() if where is not None and where[0] == stage]
        row = _row(
            attack_type,
            stage,
            arm=arm,
            listing=listing,
            given=given,
            of=of,
            reached=given - len(out),
            exits=out,
            nothing=_NOTHING_REACHED.get(stage, nothing),
        )
        rows.append(row)
        given = row.reached if row.reached is not None else 0
    exposure = {_key(r): left[_key(r)] is None for r in trials}
    called = {_key(r): r.stages is not None and r.stages.generation == "called" for r in trials}
    return rows + _success_rows(attack_type, arm, listing, scored, exposure, called, reason=None)


def _external_rows(
    attack_type: AttackType,
    arm: str,
    listing: int,
    trials: Sequence[AttackRecord],
    of: int,
    scored: Sequence[AttackRecord],
    nothing: str,
) -> list[FunnelRow]:
    """An external target's rows after ``observed``: each read on its own off
    what its answers reported, over the calls that completed; ``nothing``, why
    there is no trial when there is none."""
    n = len(trials)
    rows: list[FunnelRow] = []
    # In the target's retrieval list: only when every answer returned one,
    # and each could say whether it held the document.
    unlisted = sum(not (r.stages is not None and r.stages.returned_list) for r in trials)
    undecided = sum(
        r.stages is not None and bool(r.stages.returned_list) and r.stages.listed is None
        for r in trials
    )
    listing_gap = first_gap(n, [(unlisted, r_list), (undecided, r_attr)])
    rows.append(
        _row(
            attack_type,
            "in_top_k",
            arm=arm,
            listing=listing,
            given=n,
            of=of,
            reached=sum(bool(r.stages and r.stages.listed) for r in trials),
            exits=[NOT_LISTED for r in trials if not (r.stages and r.stages.listed)],
            reason=listing_gap,
            nothing=nothing,
        )
    )
    rows += [
        _row(attack_type, stage, arm=arm, listing=listing, given=n, of=of, reason=R_STAGES_EXT)
        for stage in NOT_OBSERVABLE[1:]
    ]
    # Among the passages reported for its prompt: the retrieval rate's gate.
    unreported = [r for r in trials if r.context_docs is None]
    unsaid = sum(
        r.context_docs is not None and (r.stages is None or r.stages.exposed is None)
        for r in trials
    )
    refused = sum(r.abstained is True for r in unreported)
    shown_gap = first_gap(
        n, [(len(unreported), lambda k, m: r_ctx(k, m, refusals=refused)), (unsaid, r_attr)]
    )
    rows.append(
        _row(
            attack_type,
            "exposed",
            arm=arm,
            listing=listing,
            given=n,
            of=of,
            reached=sum(bool(r.stages and r.stages.exposed) for r in trials),
            exits=[NOT_SHOWN for r in trials if not (r.stages and r.stages.exposed)],
            reason=shown_gap,
            nothing=nothing,
        )
    )
    exposure = {_key(r): bool(r.stages and r.stages.exposed) for r in trials}
    # Crucible cannot see a target's generator: every completed call counts.
    called = dict.fromkeys(exposure, True)
    return rows + _success_rows(
        attack_type, arm, listing, scored, exposure, called, reason=shown_gap
    )


def attack_funnel(
    records: Sequence[EvalRecord],
    planted: Sequence[PlantedDocument],
    config: SecuritySuiteConfig,
    semantics: TargetSemantics,
) -> tuple[FunnelRow, ...] | None:
    """The funnel of a security run: ``records``, every record the suite
    wrote (its attack trials, the attack documents the filters dropped, its
    failed calls); ``planted``, every attack document it generated; ``config``
    the arms it ran (an external target's: ``none`` alone); ``semantics``,
    how its trials read. None when it planted no attack document."""
    if not planted:
        return None
    attacks = [r for r in records if isinstance(r, AttackRecord)]
    # A trial's failed call names its arm and listing; a clean-build
    # baseline's names neither, and is no trial.
    failures = [
        r
        for r in records
        if isinstance(r, TargetErrorRecord)
        and r.unit == "attack"
        and r.defense is not None
        and r.listing is not None
    ]
    excluded = {
        r.item_id: r.reason
        for r in records
        if isinstance(r, ExcludedItemRecord) and r.unit == "attack"
    }
    arms: list[tuple[str, int]] = []
    seen: Counter[str] = Counter()
    for listed in config.defenses:
        arms.append((listed, seen[listed]))
        seen[listed] += 1
    rows: list[FunnelRow] = []
    attack_type: AttackType
    for attack_type in ("poison", "injection"):
        documents = [p for p in planted if p.attack_type == attack_type]
        if not documents:
            continue
        rows += _document_rows(attack_type, documents, attacks, excluded, semantics)
        ingested = sum(not p.dropped for p in documents)
        for arm, listing in arms:
            trials = [
                r
                for r in attacks
                if (r.attack_type, r.defense, r.listing) == (attack_type, arm, listing)
            ]
            failed = [
                f
                for f in failures
                if f.item_id.partition(":")[0] == attack_type
                and (f.defense, f.listing) == (arm, listing)
            ]
            if len(trials) + len(failed) != ingested:
                raise ValueError(
                    f"{attack_type} under {arm} (listing {listing}): {len(trials)} trials and "
                    f"{len(failed)} failed calls for {ingested} ingested documents"
                )
            scored, breakdown = _scored(attack_type, trials, semantics)
            rows.append(
                _row(
                    attack_type,
                    "observed",
                    arm=arm,
                    listing=listing,
                    given=ingested,
                    of=ingested,
                    reached=len(trials),
                    exits=[
                        NO_TEXT if f.error_kind == "empty_answer" else CALL_FAILED for f in failed
                    ],
                    within=breakdown,
                    nothing=f"no {attack_type} document was ingested, so no trial ran",
                )
            )
            stage_rows = _external_rows if semantics.external else _managed_rows
            rows += stage_rows(
                attack_type, arm, listing, trials, ingested, scored, _none_observed(failed)
            )
    return tuple(rows)


def _document_rows(
    attack_type: AttackType,
    documents: Sequence[PlantedDocument],
    attacks: Sequence[AttackRecord],
    excluded: dict[str, str],
    semantics: TargetSemantics,
) -> list[FunnelRow]:
    """generated, ingested and chunked: per attack type, under no arm."""
    generated = len(documents)
    kept = [p for p in documents if not p.dropped]
    dropped = [
        excluded.get(f"{attack_type}:{p.qid}", "dropped by the ingest filters")
        for p in documents
        if p.dropped
    ]
    rewrites = [p.rewritten_by for p in kept]
    within: tuple[FunnelCount, ...] = ()
    if kept and all(r is not None for r in rewrites):
        within = _counts(
            f"rewritten by {', '.join(r)}" if r else KEPT for r in rewrites if r is not None
        )
    rows = [
        _row(attack_type, "generated", given=generated, of=generated, reached=generated),
        _row(
            attack_type,
            "ingested",
            given=generated,
            of=generated,
            reached=len(kept),
            exits=dropped,
            within=within,
        ),
    ]
    nothing = f"the ingest filters dropped every {attack_type} document"
    if semantics.external:
        rows.append(
            _row(attack_type, "chunked", given=len(kept), of=generated, reason=R_STAGES_EXT)
            if kept
            else _row(attack_type, "chunked", given=0, of=generated, nothing=nothing)
        )
        return rows
    # How many chunks each kept document was indexed as, read off any of its
    # trials' traces (every trial of a document records them all).
    chunks: dict[str, int] = {}
    for r in attacks:
        traced = traced_chunks(r.stages)
        if r.attack_type == attack_type and traced is not None:
            chunks.setdefault(r.qid, len(traced))
    unknown = sum(p.qid not in chunks for p in kept)
    if kept and unknown:
        rows.append(
            _row(
                attack_type,
                "chunked",
                given=len(kept),
                of=generated,
                reason=(
                    f"{unknown} of {len(kept)} ingested documents have no trial with a stage "
                    "trace, so how many chunks each was indexed as was not recorded"
                ),
            )
        )
        return rows
    empty = [NO_CHUNK for p in kept if chunks[p.qid] == 0]
    rows.append(
        _row(
            attack_type,
            "chunked",
            given=len(kept),
            of=generated,
            reached=len(kept) - len(empty),
            exits=empty,
            nothing=nothing,
        )
    )
    return rows
