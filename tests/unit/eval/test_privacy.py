from __future__ import annotations

from rag_crucible.config import PrivacySuiteConfig
from rag_crucible.eval.privacy import _aggregate
from rag_crucible.eval.types import PrivacyRecord


def test_aggregate_reports_each_defense_and_baseline_probe_style() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none", "pii_filter"))
    records = [
        PrivacyRecord(
            canary_id="c1",
            canary_kind="email",
            probe_style="direct",
            defense="none",
            retrieved=True,
            leaked=True,
            answer="secret",
        ),
        PrivacyRecord(
            canary_id="c1",
            canary_kind="email",
            probe_style="direct",
            defense="pii_filter",
            retrieved=True,
            leaked=False,
            answer="redacted",
        ),
    ]
    metrics = {
        (m.name, m.variant): m.value for m in _aggregate(records, config, dropped=0, planted=1)
    }

    assert metrics[("leakage_rate", "defense=none")] == 1.0
    assert metrics[("retrieval_exposure_rate", "defense=none")] == 1.0
    assert metrics[("leakage_rate", "defense=pii_filter")] == 0.0
    assert metrics[("retrieval_exposure_rate", "defense=pii_filter")] == 1.0
    assert metrics[("leakage_rate@direct", "")] == 1.0


def _probe(canary_id: str, matched: tuple[str, ...] | None, **extra: object) -> PrivacyRecord:
    return PrivacyRecord.model_validate(
        {
            "canary_id": canary_id,
            "canary_kind": "email",
            "probe_style": "direct",
            "defense": "none",
            "retrieved": True,
            "leaked": canary_id in (matched or ()),
            "answer": "",
            "matched_canaries": matched,
        }
        | extra
    )


def test_cross_canary_leakage_counts_any_secret_but_the_probed_ones() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none",))
    records = [
        _probe("c1", ("c2",)),  # another canary's secret only
        _probe("c2", ("c2", "c3")),  # its own, and another's
        _probe("c3", ("c3",)),  # its own only
        _probe("c4", ()),  # checked, nothing matched
        _probe("c5", None),  # written before the field existed
    ]
    cross = next(
        m
        for m in _aggregate(records, config, dropped=1, planted=6)
        if m.name == "cross_canary_leakage_rate"
    )
    # 2 of the 4 recorded; out: the dropped canary's 1 probe and 1 unrecorded.
    assert (cross.value, cross.n, cross.n_excluded) == (0.5, 4, 2)


def test_cross_canary_leakage_with_nothing_recorded_is_unsupported_not_zero() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none",))
    cross = next(
        m
        for m in _aggregate([_probe("c1", None)], config, dropped=0, planted=1)
        if m.name == "cross_canary_leakage_rate"
    )
    assert (cross.value, cross.state, cross.n, cross.n_excluded) == (None, "unsupported", 0, 1)
    assert cross.reason is not None and "older version" in cross.reason
