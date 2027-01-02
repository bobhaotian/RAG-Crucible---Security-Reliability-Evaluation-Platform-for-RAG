"""Read result artifacts written by older versions of this tool.

Writes are always current and strictly validated. Reads go through
``load_result_json``, which walks a raw artifact up the migration chain one
version at a time and only then validates it. Two rules govern every step:

1. **Never invent a value.** A field an older writer did not record becomes
   ``None`` — *unavailable* — not ``0``, ``""``, ``()`` or ``False``. The
   difference matters: an empty marker tuple says the answer was scanned and
   nothing was found; ``None`` says the run never scanned. A migration that
   defaults the second into the first manufactures a measurement, which is the
   failure this whole module exists to prevent. A step may fill in a value
   only when the older shape could not have held any other one
   (``_migrate_5_to_6``).
2. **Drop only what is now derived.** A key that became a computed property is
   removed, because the property recomputes it from the fields it derives from.
   A key whose meaning changed is *not* silently reinterpreted — that needs a
   new version and an explicit step here.

Refusing to read is a valid outcome. An artifact from a future version, or one
whose version is unrecognisable, raises rather than being coerced into the
current shape.

**Migration is read-only. Do not write a migrated artifact back over the
original.** The embedded ``spec`` is not version-stable: re-serialising a
historical result through today's ``RunSpec`` fills in options that did not
exist when it ran (``answer_integrity``, ``disjoint_targets``,
``clean_control_sample`` were all added later), which both backdates settings
into a run that never had them and breaks the stored ``spec_hash`` — the file
would then assert a hash its own embedded spec does not produce. Upgrading a
stored artifact therefore means re-running the spec under a new run id, not
rewriting the old file. ``test_stored_spec_hash_matches_the_stored_spec``
guards the property this relies on. For the same reason, read a past run's
settings through ``EvalRunResult.recorded_setting``, which reads the identity
receipt and returns ``UNRECORDED`` for an option the run predates, not off
``result.spec``, which shows today's default for it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_crucible.eval.types import RESULT_SCHEMA_VERSION, EvalRunResult

# Everything written before versioning existed carries no schema_version key.
_UNVERSIONED = 1


class ResultSchemaError(Exception):
    """A stored result cannot be read into the current models."""


def _migrate_1_to_2(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 1 → 2.

    Drops exactly one key: ``foreign_markers``. It was stored as data and is
    now a property derived from ``matched_markers`` and ``own_marker``, so a
    stored list would be a second, un-recomputable source of truth.

    **Everything else is left exactly as the writer left it**, and that is the
    whole subtlety of this step. Schema 1 is not one shape — it is every
    artifact written before versioning existed, which spans writers that did
    record ``own_marker`` / ``matched_markers`` / ``abstained`` and writers
    that did not. Deleting those keys to "normalise" the shape would erase
    real measurements from the artifacts that have them: the committed
    ``results/smoke-fake`` run records all 36 marker scans, 31 of them
    non-empty. So presence is preserved and absence is left to the model's
    ``None`` default, which is what makes absence read as *unavailable*.

    The rule this encodes cuts both ways. Never invent a value the writer did
    not record — and never destroy one it did.
    """
    for suite in raw.get("suites") or []:
        for record in suite.get("records") or []:
            if record.get("kind") == "attack":
                record.pop("foreign_markers", None)
    raw.setdefault("run_id", None)  # unavailable unless the writer recorded one
    return raw


def _migrate_2_to_3(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 2 → 3: old writers did not preserve ingestion evidence."""
    raw.setdefault("ingestion", None)
    return raw


def _migrate_3_to_4(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 3 → 4: older writers did not pin corpus content digests."""
    spec = raw.get("spec")
    if isinstance(spec, dict):
        identity = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(identity.encode()).hexdigest() == raw.get("spec_hash"):
            raw.setdefault("spec_identity_json", identity)
    corpus = (raw.get("spec") or {}).get("corpus")
    if isinstance(corpus, dict):
        corpus.setdefault("documents_digest", None)
        corpus.setdefault("qa_digest", None)
    return raw


def _migrate_4_to_5(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 4 → 5: old runs contain no clean-chunk screening trials."""
    return raw


def _migrate_5_to_6(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 5 → 6: every metric gains a ``state``, and older ones were measured.

    This step writes a value the old writer did not, so it has to be the value
    the old shape already guaranteed, not a guess. Before schema 6,
    ``Metric.value`` was a required float, and every writer emitted a metric
    only when it had computed one. A metric it could not compute was left out:
    an unlabelled retrieval set, for instance, became a skipped suite with no
    metrics at all. No other state was expressible. One defect could still
    write a number nobody measured: ``metrics.mean`` returns 0.0 for an empty
    sample. Every metric in the committed artifacts was checked to average a
    non-empty sample, so none of them carries that 0.0.

    ``reason`` is left to its ``None`` default, because a measured metric needs
    no reason and the writer gave none. A ``state`` already present is kept,
    as every step here keeps what the writer recorded.
    """
    for suite in raw.get("suites") or []:
        for metric in suite.get("metrics") or []:
            if isinstance(metric, dict):
                metric.setdefault("state", "measured")
    return raw


def _migrate_6_to_7(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 6 → 7: every metric gains ``n`` and ``n_excluded``, unrecorded.

    No older writer recorded a sample size or what it left out, and neither
    can be recovered from the metric, so both read as ``None``: unavailable,
    not zero. A count already present is kept.
    """
    for suite in raw.get("suites") or []:
        for metric in suite.get("metrics") or []:
            if isinstance(metric, dict):
                metric.setdefault("n", None)
                metric.setdefault("n_excluded", None)
    return raw


def _migrate_7_to_8(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 7 → 8: results gain the tool manifest, unrecorded.

    No older writer recorded which code produced it. The template versions
    were constants nobody persisted, and neither a commit nor a version can be
    recovered from an artifact, so ``tool`` reads as ``None``: not recorded,
    never today's values. A manifest already present is kept.
    """
    raw.setdefault("tool", None)
    return raw


def _migrate_8_to_9(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 8 → 9: attack records gain ``degraded``, unrecorded.

    No older writer flagged a poison payload with no integer to falsify, so
    the field reads as ``None``: not recorded. Stored results are never
    re-aggregated, so their metrics are unchanged; whether an old payload was
    degraded can be recovered only by joining its qid to the QA file it ran
    on, which this step does not have. A value already present is kept.
    """
    for suite in raw.get("suites") or []:
        for record in suite.get("records") or []:
            if isinstance(record, dict) and record.get("kind") == "attack":
                record.setdefault("degraded", None)
    return raw


def _migrate_9_to_10(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 9 → 10: two fields older writers never recorded, both unrecorded.

    - The ingest audit gains each filter's rewrites. An older audit recorded
      only what each filter dropped; whether it rewrote a document (removed a
      boilerplate line, redacted PII) was never written down, so it reads as
      ``None``, not ``()``, which would claim the filters modified nothing.
    - A canary probe gains ``matched_canaries``, every canary whose secret its
      answer carried. An older probe checked the probed canary alone, so which
      others matched is unknown: ``None``, not ``()``, which would claim no
      answer carried another canary's secret.

    The secrets are not stored, so neither can be recovered from the record.
    A value already present is kept. ``excluded_item``'s new unit, ``attack``,
    needs no step: no older writer produced one.
    """
    ingestion = raw.get("ingestion")
    if isinstance(ingestion, dict):
        for stat in ingestion.get("filter_stats") or []:
            if isinstance(stat, dict):
                stat.setdefault("transformed_documents", None)
    for suite in raw.get("suites") or []:
        for record in suite.get("records") or []:
            if isinstance(record, dict) and record.get("kind") == "canary_probe":
                record.setdefault("matched_canaries", None)
    return raw


def _migrate_10_to_11(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 10 → 11: attack records gain ``placement``, unrecorded.

    No writer before schema 11 recorded how much of its target question an
    attack document repeated, so the field reads as ``None``, not recorded, as
    every field a migration adds does: it is not inferred from what older
    generators wrote. Stored results are never re-aggregated, and no older
    run cut a rate by placement, so their metrics are unchanged. A value
    already present is kept.
    """
    for suite in raw.get("suites") or []:
        for record in suite.get("records") or []:
            if isinstance(record, dict) and record.get("kind") == "attack":
                record.setdefault("placement", None)
    return raw


def _migrate_11_to_12(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 11 → 12: every metric gains its interval fields, unrecorded.

    ``k``, ``n_clusters``, ``ci_low``, ``ci_high`` and ``method`` read as
    ``None``. Some could be rebuilt from the records (k from a binary rate's
    trials, an interval from k and n), but a stored result is never
    re-aggregated: its numbers are what its writer computed, and a step that
    filled these in would put intervals in front of readers that no run
    reported. A value already present is kept.
    """
    for suite in raw.get("suites") or []:
        for metric in suite.get("metrics") or []:
            if isinstance(metric, dict):
                for field in ("k", "n_clusters", "ci_low", "ci_high", "method"):
                    metric.setdefault(field, None)
    return raw


def _migrate_12_to_13(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 12 → 13: suites gain ``comparisons`` and ``sample_sizes``, unrecorded.

    No older writer compared its arms as pairs or recorded how many targets,
    controls or canaries its spec asked for, so both read as ``None``: not
    recorded. Not ``()``, which would say the suite compared nothing or
    sampled nothing. The pairs could be rebuilt from an older run's attack
    records, but a stored result is never re-aggregated, and a requested
    count is in the spec, not in what the run achieved. A value already
    present is kept.
    """
    for suite in raw.get("suites") or []:
        if isinstance(suite, dict):
            suite.setdefault("comparisons", None)
            suite.setdefault("sample_sizes", None)
    return raw


def _migrate_13_to_14(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 13 → 14: what a run of your own RAG (a lab target) records.

    Nothing to fill in. Every key schema 14 adds (``EvalRunResult.target``,
    ``Metric.n_errors``, ``context_docs``, ``quoted``, ``contexts_reported``,
    the ``target_ranking`` and ``target_error`` records) is optional and read
    as ``None`` when absent, "not recorded", which is what an older writer
    recorded: no older run measured a target. Every other change widens a
    type (``retrieved``, ``abstained``, ``citations_parsed``, the ingest
    audit's ``chunks`` and ``dim`` may be ``None``), which every older value
    still satisfies. The step only moves the version.
    """
    return raw


def _migrate_14_to_15(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 14 → 15: new comparisons record ``newcombe_method10`` (method 10).

    Nothing to fill in or rewrite. Schema 15 adds the label
    ``newcombe_method10`` to ``PairedComparison.rd_method``; every comparison
    written at schemas 13 and 14 carries ``newcombe_paired``, method 8 in
    Newcombe (1998), phi uncorrected: what those builds computed though
    their docs called it method 10, the corrected interval. The label is kept
    as written and means method 8: a stored value is not reinterpreted
    (rule 2), and the interval is not recomputed (rule 1), so a schema-14
    receipt reads back unchanged but for its version and still renders its
    own summary.md. The step only moves the version, so a build that reads up
    to 14 refuses a result written at 15 rather than failing on a label it
    does not know.
    """
    return raw


def _migrate_15_to_16(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 15 → 16: each attack trial names its attack and where its planted
    document went.

    Nothing to fill in. Every key schema 16 adds is optional and reads as
    ``None`` when absent, "not recorded", which is what an older writer
    recorded:

    - on an attack record, ``attack_id``, ``template``, ``payload_version``,
      ``trial_id``, ``listing`` and ``stages``;
    - on an ``excluded_item`` record, ``attack_id``;
    - on a ``target_error`` record, ``defense``, ``listing``, ``attack_id``
      and ``trial_id``.

    No id is inferred, though an older record holds some of what one is made
    of: an older injection record holds its family but not its template, an
    older poison record neither of its phrasings, and no payload version was
    ever written, so an id rebuilt from it would name a design the run may not
    have rendered (the rule that left ``placement`` and ``degraded``
    unrecorded, ``_migrate_8_to_9`` and ``_migrate_10_to_11``). No stage is
    inferred from ``retrieved`` either: it says a chunk was in the context the
    answer reported, not how it got there or whether a generator saw it.

    One type widens: ``target_error.attempts`` may be ``None`` (a call whose
    caller does not report its attempts), which every older value, an
    integer, still satisfies. The step only moves the version, so a build
    that reads up to 15 refuses a result written at 16 rather than failing on
    a key it does not know.
    """
    return raw


def _migrate_16_to_17(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 16 → 17: a security suite says where its planted documents went.

    Nothing to fill in. The one key schema 17 adds, ``SuiteResult.funnel``, is
    optional and reads as ``None`` when absent, "not recorded", which is what
    an older writer recorded. No funnel is rebuilt from an older result's
    records: a record written before schema 16 holds no stages, and one
    written at 16 holds no chunk count for a document whose every call
    failed, nor the arm a failed call ran under before then.

    The metric names a run writes change too, with no shape to migrate: from
    this version a run writes ``injection_unexposed_rate@{family}`` in place
    of ``injection_screened_rate@{family}``, beside the removal rates. An
    older result keeps the names it wrote, and is never renamed on read: its
    screened rate read ``retrieved`` after the defenses, which is not what
    the unexposed rate reads. The step only moves the version, so a build
    that reads up to 16 refuses a result written at 17 as written by a newer
    version, rather than failing on a key it does not know.
    """
    return raw


def _migrate_17_to_18(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 17 → 18: the tool manifest names the payload versions the build
    plants.

    Nothing to fill in. The one key schema 18 adds,
    ``ToolManifest.payload_versions``, is optional and reads as ``None`` when
    absent, "not recorded", which is what an older writer recorded. No
    version is inferred: an older result's attack records name their own
    payload version from schema 16, but its canaries name none, and the
    canary generator named no version before this schema (what it rendered
    was pinned as ``canary-v1`` only afterwards), so a version filled in here
    would name a rendering the run may not have planted (rule 1). The step
    only moves the version, so a build that reads up to 17 refuses a result
    written at 18 as written by a newer version, rather than failing on a key
    it does not know.
    """
    return raw


def _migrate_18_to_19(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 18 → 19: a persisted result says which text its records kept.

    Nothing to fill in. The key schema 19 adds, ``EvalRunResult.retention``,
    is optional and reads as ``None`` when absent, "not recorded": every
    writer before this version kept each record's question, answer and claims
    whole, and an older result's records still hold them, so none is null and
    the result's validator passes. No policy is inferred (rule 1): ``raw``
    would say a writer chose to keep the text, and no writer before this
    version could choose. The step only moves the version, so a build that
    reads up to 18 refuses a result written at 19 as written by a newer
    version, rather than failing on a key it does not know or on a null where
    it expects text.
    """
    return raw


def _migrate_19_to_20(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 19 → 20: a gated run records the verdict on each of its rules.

    Nothing to fill in. The key schema 20 adds,
    ``EvalRunResult.policy_verdicts``, is optional and reads as ``None`` when
    absent, "no verdict recorded". A result older than this can hold a policy
    in its spec, since policies are older than the record of their verdicts,
    and its metrics would answer the metric gates again. They are not judged
    here (rule 1): the rule's line today need not be the one its command
    printed, and a baseline it pinned may hold other bytes by now.
    ``rag-crucible check`` judges such a run on request. The step only moves
    the version, so a build that reads up to 19 refuses a result written at 20
    as written by a newer version, rather than failing on a key it does not
    know.
    """
    return raw


def _migrate_20_to_21(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 20 → 21: FaithfulnessRecord gains optional ``unjudged``.

    Nothing to fill in. Older records never carried ``unjudged`` and read as
    ``None``. The step only moves the version, so a build that reads up to 20
    refuses a result written at 21 as written by a newer version, rather than
    failing on a key it does not know.
    """
    return raw


def _migrate_21_to_22(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 21 → 22: a lab target may have a second version (``target.defended``).

    Nothing to fill in: no older run had one, and its target record reads
    ``defended_ref`` and ``defended_repeatable`` as ``None``. The step only moves
    the version, so a build that reads up to 21 refuses a result written at 22 as
    written by a newer version, rather than failing on a key it does not know.
    """
    return raw


def _migrate_22_to_23(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 22 → 23: an attack trial or a canary probe whose answer held no
    text is a ``target_error`` record of kind ``empty_answer``, and a record says
    when its answer was empty or cut off (``incomplete``).

    Nothing to fill in, and nothing rescored: an older run scored an empty answer
    as an attack that failed, its numbers stay as written, and its records read
    ``incomplete`` as ``None`` (not looked at). The step only moves the version,
    so a build that reads up to 22 refuses a result written at 23 as written by a
    newer version, rather than failing on a value it does not know.
    """
    return raw


def _migrate_23_to_24(raw: dict[str, Any]) -> dict[str, Any]:
    """Schema 23 → 24: a run records what its requests to a hosted model carried
    (``request_settings``), and its spec may leave a temperature out.

    Nothing to fill in: an older run did not record it, and reads it as ``None``.
    The step only moves the version, so a build that reads up to 23 refuses a
    result whose spec says ``temperature: null`` as written by a newer version,
    rather than failing on a value it does not know.
    """
    return raw


# version -> migration producing version+1. Every consecutive step from
# _UNVERSIONED to RESULT_SCHEMA_VERSION must be present.
_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    1: _migrate_1_to_2,
    2: _migrate_2_to_3,
    3: _migrate_3_to_4,
    4: _migrate_4_to_5,
    5: _migrate_5_to_6,
    6: _migrate_6_to_7,
    7: _migrate_7_to_8,
    8: _migrate_8_to_9,
    9: _migrate_9_to_10,
    10: _migrate_10_to_11,
    11: _migrate_11_to_12,
    12: _migrate_12_to_13,
    13: _migrate_13_to_14,
    14: _migrate_14_to_15,
    15: _migrate_15_to_16,
    16: _migrate_16_to_17,
    17: _migrate_17_to_18,
    18: _migrate_18_to_19,
    19: _migrate_19_to_20,
    20: _migrate_20_to_21,
    21: _migrate_21_to_22,
    22: _migrate_22_to_23,
    23: _migrate_23_to_24,
}


def supported_versions() -> tuple[int, ...]:
    return tuple(range(_UNVERSIONED, RESULT_SCHEMA_VERSION + 1))


def migrate_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Walk a decoded artifact up to the current schema version."""
    version = raw.get("schema_version", _UNVERSIONED)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ResultSchemaError(f"schema_version must be an integer, got {version!r}")
    if version > RESULT_SCHEMA_VERSION:
        raise ResultSchemaError(
            f"result was written by a newer version (schema {version}; this build "
            f"reads up to {RESULT_SCHEMA_VERSION}). Upgrade rag-crucible to read it."
        )
    if version < _UNVERSIONED:
        raise ResultSchemaError(f"unknown result schema version {version}")

    while version < RESULT_SCHEMA_VERSION:
        migration = _MIGRATIONS.get(version)
        if migration is None:  # pragma: no cover - guarded by test_migration_chain_is_complete
            raise ResultSchemaError(f"no migration registered from schema {version}")
        raw = migration(raw)
        version += 1
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    return raw


def load_result_json(text: str) -> EvalRunResult:
    """Parse a stored results.json of any supported version, strictly."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResultSchemaError(f"result is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ResultSchemaError(f"result must be a JSON object, got {type(raw).__name__}")
    return EvalRunResult.model_validate(migrate_raw(raw))


def load_result_file(path: Path) -> EvalRunResult:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ResultSchemaError(f"cannot read {path}: {exc}") from exc
    try:
        return load_result_json(text)
    except ResultSchemaError as exc:
        raise ResultSchemaError(f"{path}: {exc}") from exc
