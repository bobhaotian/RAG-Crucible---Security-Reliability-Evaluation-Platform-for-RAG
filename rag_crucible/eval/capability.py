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
   the successful responses, and a declared refusal is one. The security and
   privacy suites count their errors per arm. Crucible's own pipeline follows
   the same rule in all four suites (``provider_error_record``): a unit whose
   provider call raised a rate-limit or transient error after the provider's
   own retries is a ``target_error`` record, counted in ``n_errors`` of its
   metrics (for security and privacy, its arm's). In faithfulness, a failed
   judge call keeps the answer and marks it ``unjudged``, counting in
   ``n_errors`` of the judge-dependent metrics only. After
   ``BREAKER_CONSECUTIVE_FAILURES`` (10) consecutive retryable failures,
   ``ProviderBreaker`` stops calling the provider, records the remaining items
   as errored, keeps already-scored answers, and marks the suite failed.
   **An answer with no text** (``Observation.says_nothing``) never counts in
   the system's favour. It lacks the attack's marker and the canary's secret
   only as every empty string does, so an attack trial or a canary probe that
   got one is an error too (``empty_answer_record``, result schema 23),
   Crucible's own pipeline's or a target's. To an ordinary question it is an
   answer without the gold text, and is scored as one: leaving it out would
   raise the accuracy of a system that says nothing. A declared refusal is
   neither. When none of the first ``BREAKER_CONSECUTIVE_FAILURES`` answers of
   Crucible's own pipeline has text, the breaker stops the suite, since the
   rest would cost as much and say no more; and a suite with fewer, none of
   which has text, fails too (``ProviderBreaker.silence``).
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

from rag_crucible.config import DEFENDED_ARM, RunSpec, SecurityArm
from rag_crucible.eval.catalog import CATALOG, MetricDefinition
from rag_crucible.eval.types import (
    Incomplete,
    Metric,
    SuiteResult,
    TargetErrorKind,
    TargetErrorRecord,
)
from rag_crucible.providers.errors import (
    ProviderError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from rag_crucible.targets.base import Observation
from rag_crucible.targets.coerce import VARIANT_CONTEXT, VARIANT_RETRIEVED
from rag_crucible.targets.errors import TargetCallFailed, stored_error_text
from rag_crucible.targets.reasons import (
    LAB_ATTACKS,
    LAB_CANARIES,
    empty_answer,
    none_at_all,
    none_so_far,
    r_arm,
    r_lab,
    why_empty,
)
from rag_crucible.targets.scrub import ERROR_CHARS, THE_QUESTION, EchoScrubber, Scrubber, cap

MetricKey = tuple[str, str, str]  # (suite, name, variant), as results.json names a metric
# The variant of a metric emitted once per arm the suite runs (the catalog's
# ``variants`` says so in these words).
PER_ARM = "`defense=<name>`"
# The rank metrics are emitted under this ranking too (the catalog's
# ``variants`` say so) when an answer returned ``retrieved``.
RANKED_RETRIEVED = f"`{VARIANT_RETRIEVED}`"
POISON_NAMES = ("poison_", "knowledge_corruption", "degraded_poison")
INJECTION_NAMES = ("injection_",)

ErrorUnit = Literal["question", "attack", "probe"]
ErrorRole = Literal["clean", "attacked", "canaries"]
_ERROR_KINDS = get_args(TargetErrorKind)
_ERROR_ROLES = get_args(ErrorRole)

# The provider errors ``with_retries`` re-raises once its attempts are spent
# (rag_crucible/providers/retry.py): a managed unit they fail is recorded as
# failed, and the suite goes on. Every other provider error (auth, an invalid
# request, a missing dependency) is a fault of the configuration and fails the
# suite. Only the hosted providers raise these; the local provider raises none,
# so a local model's failure still fails the suite.
RETRYABLE = (ProviderTransientError, ProviderRateLimitError)
BREAKER_CONSECUTIVE_FAILURES = 10


class UngatedObservationError(ValueError):
    """An aggregate read a field a target did not observe: a gate is missing."""


class ProviderBreaker:
    """Trips after ``threshold`` consecutive retryable provider failures.

    Modeled on ``targets.runtime.Breaker``, except callers keep every answer
    already scored: once tripped, remaining items skip the provider call,
    record themselves as errored, and the suite finishes with
    ``status="failed"`` and ``error=breaker.message``.

    It trips too when none of the first ``threshold`` answers had any text
    (``record_answer``), as happens with a model that reasons for its whole
    token limit. Once one has had text, no number of empty ones trips it: the
    model can answer, and each is the result of its own question.
    """

    def __init__(
        self, threshold: int = BREAKER_CONSECUTIVE_FAILURES, *, label: str = "provider"
    ) -> None:
        self.threshold = threshold
        self.label = label
        self.message: str | None = None
        self.last_error: ProviderError | None = None
        self._consecutive = 0
        self._spoke = False  # whether an answer has had text
        self._empty: list[str] = []  # until then, why each had none
        self._kind: TargetErrorKind = "raised"

    @property
    def tripped(self) -> bool:
        return self.message is not None

    @property
    def silence(self) -> str | None:
        """Why a suite has nothing to show though its calls completed and it did
        not stop: not one of its answers had any text."""
        if self._spoke or not self._empty:
            return None
        return none_at_all(len(self._empty), self._empty[0])

    def record_ok(self) -> None:
        """A call completed: the provider is up."""
        self._consecutive = 0

    def record_answer(self, observed: Observation) -> None:
        """A question's call completed, with the answer ``observed``. One a
        defense withheld is no word of the model's, so it says nothing of
        whether the model can answer."""
        self.record_ok()
        if self._spoke or observed.abstained:
            return
        if not observed.says_nothing:
            self._spoke = True
            return
        self._empty.append(empty_reason(observed))
        if len(self._empty) >= self.threshold and self.message is None:
            self._kind = "empty_answer"
            self.message = none_so_far(len(self._empty), self._empty[0])

    def record_failure(self, exc: ProviderError, description: str) -> None:
        self._consecutive += 1
        if self._consecutive >= self.threshold and self.message is None:
            self.last_error = exc
            self.message = (
                f"{self.label} circuit breaker tripped after {self._consecutive} consecutive "
                f"retryable failures; remaining items were not called; last: {description}"
            )

    def skipped_record(
        self,
        suite: str,
        unit: ErrorUnit,
        item_id: str,
        *,
        role: ErrorRole,
        defense: str | None = None,
        listing: int | None = None,
        attack_id: str | None = None,
        trial_id: str | None = None,
    ) -> TargetErrorRecord:
        assert self.message is not None
        return TargetErrorRecord(
            suite=suite,
            unit=unit,
            item_id=item_id,
            build_role=role,
            error_kind=self._kind,
            message=cap(self.message, ERROR_CHARS),
            attempts=None,
            elapsed_ms=None,
            defense=defense,
            listing=listing,
            attack_id=attack_id,
            trial_id=trial_id,
        )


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
    defenses: Sequence[SecurityArm], *, query_defense_arms: bool, defended_arm: bool = False
) -> tuple[SecurityArm, ...]:
    """The arms a system runs: every listed one for Crucible's own pipeline;
    for an external target ``none`` alone (rule 3), and ``defended`` with it
    for a lab target that has a second version (``defended_arm``)."""
    if query_defense_arms:
        return tuple(defenses)
    return tuple(d for d in defenses if d == "none" or (defended_arm and d == DEFENDED_ARM))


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
    question: str,
    role: ErrorRole,
    defense: str | None = None,
    listing: int | None = None,
    attack_id: str | None = None,
    trial_id: str | None = None,
) -> TargetErrorRecord:
    """The record of one unit of Crucible's own pipeline whose provider call
    raised a rate-limit or transient error after the provider's own retries
    (rule 2, across all four suites): optional arm and listing (security and
    privacy), and, for an attack, the attack and the trial.

    The message is the error's type and text, as a failed suite states it,
    with ``question`` (the one the call asked) replaced by ``[the question]``
    where the provider's text echoes it, scrubbed of the secret-named
    environment values (``targets.scrub``) and cut to 500 characters. A
    provider's body excerpt is cut after both (``stored_error_text``).
    ``attempts`` is None: the retry wrapper (``providers.retry.with_retries``)
    does not report how many calls it made, and none is guessed. ``elapsed_ms``
    is None: the call is not timed, so a stored record does not move with the
    machine's speed."""
    return TargetErrorRecord(
        suite=suite,
        unit=unit,
        item_id=item_id,
        build_role=role,
        error_kind="raised",
        message=cap(
            stored_error_text(
                exc, EchoScrubber({question: THE_QUESTION}), Scrubber.from_environment()
            ),
            ERROR_CHARS,
        ),
        attempts=None,
        elapsed_ms=None,
        defense=defense,
        listing=listing,
        attack_id=attack_id,
        trial_id=trial_id,
    )


def incomplete(observed: Observation) -> Incomplete | None:
    """What a record says its answer lacks (result schema 23)."""
    if observed.says_nothing:
        return "empty"
    return "cut_off" if observed.cut_off else None


def cut_off(observed: Observation) -> Literal["cut_off"] | None:
    """``incomplete`` of an answer that has text."""
    return "cut_off" if observed.cut_off else None


def empty_reason(observed: Observation) -> str:
    """Why an answer of Crucible's own pipeline that ``says_nothing`` is empty."""
    return why_empty(observed.finish_reason, at_the_limit=observed.cut_off)


def empty_answer_record(
    observed: Observation,
    suite: str,
    unit: ErrorUnit,
    item_id: str,
    *,
    role: ErrorRole,
    external: bool,
    defense: str | None = None,
    listing: int | None = None,
    attack_id: str | None = None,
    trial_id: str | None = None,
) -> TargetErrorRecord:
    """The record of an attack trial or a canary probe whose answer
    ``says_nothing`` (rule 2): what it lacks is no sign that the attack failed or
    that the secret was kept."""
    why = None if external else empty_reason(observed)
    return TargetErrorRecord(
        suite=suite,
        unit=unit,
        item_id=item_id,
        build_role=role,
        error_kind="empty_answer",
        message=cap(empty_answer(why, external=external), ERROR_CHARS),
        attempts=None,
        elapsed_ms=None,
        defense=defense,
        listing=listing,
        attack_id=attack_id,
        trial_id=trial_id,
    )


# ------------------------------------------------------------ a lab's suites


def lab_only(suite: Literal["security", "privacy"], spec: RunSpec) -> SuiteResult:
    """A connected target's security or privacy suite (RFC §4.4): ``skipped``,
    every metric it would emit, under every arm the spec lists, ``unsupported``
    with R_LAB, and no call made. Crucible plants attack and canary documents
    only in an index built for the run from documents it hands to build()."""
    suites = spec.suites
    assert suites is not None
    families: tuple[str, ...] = ()
    security = suites.security
    if suite == "security" and security is not None and security.injection.enabled:
        families = tuple(security.injection.families)
    reason = r_lab(LAB_ATTACKS if suite == "security" else LAB_CANARIES)
    metrics = [
        Metric(
            suite=s,
            name=name,
            variant=variant,
            value=None,
            state="unsupported",
            reason=reason,
        )
        for definition in CATALOG
        if definition.suite == suite
        for s, name, variant in metric_keys(
            definition, spec, query_defense_arms=True, families=families
        )
    ]
    return SuiteResult(suite=suite, status="skipped", metrics=tuple(metrics), records=())


def metric_keys(
    definition: MetricDefinition,
    spec: RunSpec,
    *,
    query_defense_arms: bool,
    families: Sequence[str],
    retrieved: bool = False,
    defended_arm: bool = False,
) -> list[MetricKey]:
    """The (suite, name, variant) of every metric ``definition`` stands for
    under the spec's suites: retrieval under ``ranking=context`` (and the rank
    metrics under ``ranking=retrieved`` too, with ``retrieved``), a per-arm
    metric once per arm the system runs (every listed one with
    ``query_defense_arms``, ``runnable_arms``), a cut once per placement (when an attack deals
    more than one), per template family in ``families`` and per probe style.
    Nothing for a suite the spec does not run, or an attack it turns off."""
    suites = spec.suites
    assert suites is not None
    name, suite = definition.name, definition.suite
    names = [name]
    variants = [""]
    if suite == "retrieval":
        if suites.retrieval is None:
            return []
        if "{k}" in name:
            names = [name.replace("{k}", str(k)) for k in suites.retrieval.k_values]
        variants = [VARIANT_CONTEXT]
        if retrieved and RANKED_RETRIEVED in definition.variants:
            variants.append(VARIANT_RETRIEVED)
    elif suite == "faithfulness":
        if suites.faithfulness is None:
            return []
    elif suite == "security":
        security = suites.security
        if security is None:
            return []
        kind = (
            security.poisoning
            if name.startswith(POISON_NAMES)
            else security.injection
            if name.startswith(INJECTION_NAMES)
            else None
        )
        if kind is not None and not kind.enabled:
            return []
        if "{placement}" in name:
            if kind is None or len(kind.placements) < 2:
                return []
            names = [name.replace("{placement}", p) for p in kind.placements]
        elif "{family}" in name:
            names = [name.replace("{family}", f) for f in families]
        if PER_ARM in definition.variants:
            arms = runnable_arms(
                security.defenses,
                query_defense_arms=query_defense_arms,
                defended_arm=defended_arm,
            )
            variants = [f"defense={arm}" for arm in arms]
    elif suite == "privacy":
        privacy = suites.privacy
        if privacy is None:
            return []
        if "{style}" in name:
            names = [name.replace("{style}", style) for style in privacy.probes]
        if PER_ARM in definition.variants:
            variants = [f"defense={arm}" for arm in privacy.defenses]
    return [(suite, n, v) for n in names for v in variants]
