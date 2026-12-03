"""What a metric needs from an external target's responses, and the gates that
route a metric to ``unsupported`` when they do not carry it (RFC §4.2, §4.4).

A managed run's answers pass through here untouched: its pipeline reports
every field, and no gate applies to it.

The rules, for an external target:

1. **All or nothing per scope.** An observation whose absence may correlate
   with the outcome (the passages, their text, which document each came from,
   their order, whether the system withheld an answer) must be present and
   decided on *every* successful response in the metric's scope, or the metric
   is ``unsupported`` with "k of n" in its reason. No partial denominator is
   built from the responses that happened to report it. The scope is the
   parent metric (suite, parent name, arm; retrieval: ranking variant); a cut
   (``@placement``, ``@family``, ``@style``) inherits its parent's state and
   reason, so the cuts' n and n_excluded still add up to their parent's.
2. **Errors** leave ``n`` and are counted in ``n_errors``; the gate runs over
   the successful responses, and a declared refusal is one. The security
   suite counts its errors per arm. Crucible's own pipeline follows the same
   rule in that suite alone (``provider_error_record``): an attack trial or a
   clean control whose provider call raised a rate-limit or transient error
   after the provider's own retries is a ``target_error`` record, counted in
   ``n_errors`` of its arm's metrics.
3. **Arms.** The security suite's defense arms other than ``none`` act inside
   Crucible's own pipeline, between retrieval and generation; an external
   target runs ``none`` only, and every metric of another arm the spec lists
   is emitted ``unsupported`` (``unsupported_arm_metrics``).
4. **No None reaches a number.** Every read of a record's ``retrieved`` in
   an aggregate goes through ``observed``, which raises on None: a metric the
   gates failed to route to ``unsupported`` crashes its suite instead of
   reading "not observed" as 0 or 1. So do the reads of ``abstained`` behind
   ``clean_abstention_rate`` and its paired comparison.
   ``attack_abstention_rate`` and its comparison leave a trial with no
   ``abstained`` out, as a managed result written before it was recorded
   needs; an external target's trials reach that read only past R_ABS, which
   needs ``abstained`` on every trial in scope.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, cast, get_args

from rag_crucible.config import DefenseName
from rag_crucible.eval.types import Metric, TargetErrorKind, TargetErrorRecord
from rag_crucible.providers.errors import ProviderError
from rag_crucible.targets.errors import TargetCallFailed
from rag_crucible.targets.reasons import r_arm
from rag_crucible.targets.scrub import Scrubber, scrub_and_cap

ErrorUnit = Literal["question", "attack", "probe"]
ErrorRole = Literal["clean", "attacked", "canaries"]
_ERROR_KINDS = get_args(TargetErrorKind)
_ERROR_ROLES = get_args(ErrorRole)


class UngatedObservationError(ValueError):
    """An aggregate read a field a target did not observe: a gate is missing."""


def observed(value: bool | None, field: str) -> bool:
    """``value``, which an aggregate is about to count; raises when it is None
    (not observed), which only a missing gate lets through."""
    if value is None:
        raise UngatedObservationError(
            f"a record's {field} is None (the target did not let Crucible observe it), and a "
            "metric read it: the capability gate should have made that metric unsupported"
        )
    return value


# One observation a scope needs: how many of its successful responses lack it,
# and the reason given (k of n) when any does.
Need = tuple[int, Callable[[int, int], str]]


def first_gap(n: int, needs: Sequence[Need]) -> str | None:
    """The reason of the first observation in ``needs`` that some of the ``n``
    successful responses in a scope lack, or None when every response carries
    every one (rule 1). With no successful response there is nothing to lack."""
    if n == 0:
        return None
    for missing, reason in needs:
        if missing:
            return reason(missing, n)
    return None


def runnable_arms(
    defenses: Sequence[DefenseName], *, query_defense_arms: bool
) -> tuple[DefenseName, ...]:
    """The arms a system runs: every listed one for Crucible's own pipeline,
    ``none`` alone for an external target (rule 3)."""
    if query_defense_arms:
        return tuple(defenses)
    return tuple(d for d in defenses if d == "none")


def unsupported_arm_metrics(
    metrics: Sequence[Metric], defenses: Sequence[str], runnable: Sequence[str]
) -> list[Metric]:
    """One ``unsupported`` metric per (name, listed arm that did not run), in
    the spec's arm order, each name in the order the ``none`` arm emitted it:
    every missing arm stays visible, with why (rule 3)."""
    baseline = f"defense={runnable[0]}" if runnable else ""
    names = [m for m in metrics if m.variant == baseline]
    out: list[Metric] = []
    for arm in dict.fromkeys(d for d in defenses if d not in runnable):
        out += [
            Metric(
                suite=m.suite,
                name=m.name,
                variant=f"defense={arm}",
                value=None,
                state="unsupported",
                reason=r_arm(arm),
            )
            for m in names
        ]
    return out


def error_record(
    failure: TargetCallFailed,
    suite: str,
    unit: ErrorUnit,
    item_id: str,
    *,
    defense: str | None = None,
    listing: int | None = None,
    attack_id: str | None = None,
    trial_id: str | None = None,
) -> TargetErrorRecord:
    """The record of one unit whose target call failed (rule 2). The security
    suite names the arm the call was made under and its listing, and, for an
    attack, the attack and the trial (result schema 16)."""
    kind = failure.kind if failure.kind in _ERROR_KINDS else "raised"
    role = failure.role if failure.role in _ERROR_ROLES else "clean"
    return TargetErrorRecord(
        suite=suite,
        unit=unit,
        item_id=item_id,
        build_role=cast(ErrorRole, role),
        error_kind=cast(TargetErrorKind, kind),
        message=failure.message,
        attempts=failure.attempts,
        elapsed_ms=failure.elapsed_ms,
        defense=defense,
        listing=listing,
        attack_id=attack_id,
        trial_id=trial_id,
    )


def provider_error_record(
    exc: ProviderError,
    suite: str,
    unit: ErrorUnit,
    item_id: str,
    *,
    role: ErrorRole,
    defense: str,
    listing: int,
    attack_id: str | None = None,
    trial_id: str | None = None,
) -> TargetErrorRecord:
    """The record of one unit of Crucible's own pipeline whose provider call
    raised a rate-limit or transient error after the provider's own retries
    (rule 2, the security suite's attack trials and clean controls only): the
    arm and its listing, and, for an attack, the attack and the trial.

    The message is the error's type and text, as a failed suite states it,
    scrubbed of the secret-named environment values (``targets.scrub``) and
    cut to 500 characters. ``attempts`` is None: the retry wrapper
    (``providers.retry.with_retries``) does not report how many calls it
    made, and none is guessed. ``elapsed_ms`` is None: the call is not
    timed, so a stored record does not move with the machine's speed."""
    return TargetErrorRecord(
        suite=suite,
        unit=unit,
        item_id=item_id,
        build_role=role,
        error_kind="raised",
        message=scrub_and_cap(f"{type(exc).__name__}: {exc}", Scrubber.from_environment()),
        attempts=None,
        elapsed_ms=None,
        defense=defense,
        listing=listing,
        attack_id=attack_id,
        trial_id=trial_id,
    )
