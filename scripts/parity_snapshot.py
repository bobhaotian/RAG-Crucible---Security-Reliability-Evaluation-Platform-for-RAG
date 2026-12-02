"""Record managed runs field by field: the golden that holds them still.

Nine runs of Crucible's own pipeline (the managed target) on the fake
providers, each over its own temporary copy of ``datasets/seeded``. A change
that should move no managed number (how the suites reach the system under
test, say) is checked against the snapshots this script wrote before it; a
change that moves one on purpose rewrites them, and the diff shows each value
that moved.

Recorded per run: every metric in emission order with all its fields; per suite
its status, error, comparisons, sample sizes, record count and the sha256 of its
records' canonical JSON; stage names and call counts (a changed number of
embed, retrieve, rerank or generate calls shows there); the ingestion audit; the
canonical spec; the sha256 of every generator prompt with its ``GenParams``
(the fake generator ignores them), of every (defense entry point, chunk id)
pair a defense was handed, and of every (claim, context) pair a judge was
asked about, each sorted, so the order the concurrent suites ran in does not
matter; the normalised ``results.json`` as a sha256 and ``summary.md`` in full;
and, for the runs made through the command line, each command's exit code and
output.

Normalised away: run ids, timestamps, the commit, the dirty flag, the Python
version and platform, stage latencies, the ingest duration, the spec hash
(the canonical spec it hashes is recorded, with paths), the result's
``schema_version`` (from result schema 14 on, where a managed result moved
only in it; from schema 15 a managed result also differs from what schema 14
wrote in its comparisons' intervals and ``rd_method``, method 10 for method 8,
which the goldens hold, and, where the wider interval reaches 0, in an
``interval_excludes_zero_exact_does_not`` flag it no longer carries, though no
golden's flag moves) and the temporary directory, which every absolute path
is rewritten under as ``<root>``. Every managed result is also checked to hold
no key a result of schema 13 could not hold (``keys_new_since_13``): the keys
schema 14 adds are written only when recorded, and a managed run records
none. In the
qdrant run, the in-memory client ranks hits whose scores are within 1e-6 of
each other in the order they were added, not as its own sort and the platform's
BLAS leave them (``_TiesInAddedOrder`` says why).

    uv run python scripts/parity_snapshot.py --out DIR [RUN ...]
        write each run's snapshot to DIR/<run>.json (to diff two checkouts)
    uv run python scripts/parity_snapshot.py --update [RUN ...]
        rewrite tests/golden/managed/ and tests/golden/spec_canonical.json

``tests/integration/test_managed_parity.py`` compares every run with its
golden; ``RAG_CRUCIBLE_UPDATE_GOLDEN=1`` makes it rewrite them instead.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "managed"
JUDGE_CACHE = GOLDEN_DIR / "judge-cache.jsonl"
SPEC_GOLDEN = REPO_ROOT / "tests" / "golden" / "spec_canonical.json"

RUNS = (
    "smoke-fake",
    "every-arm",
    "reference-obedient",
    "integrity-smoke",
    "qdrant",
    "scan-command",
    "submit-worker",
    "llm-judge-cached",
    "provider-error",
)

# q005 in datasets/seeded: an injection target and a clean control of
# smoke-fake's security suite, and asked by faithfulness, which asks every
# question. Privacy asks only its canaries' probes and retrieval generates
# nothing, so those two suites never send it.
FAILING_QUESTION = "How much does the SR-2 cost?"

_RUN_ID = re.compile(r"\b[0-9A-HJKMNP-TV-Z]{26}\b")
_DURATION = re.compile(r"(duration\s*:\s*)[0-9.]+s")


@dataclass
class Exposure:
    """What the system under test and the judge received, by entry point."""

    prompts: list[str] = field(default_factory=list)
    defense_inputs: list[tuple[str, str]] = field(default_factory=list)
    judge_inputs: list[tuple[str, str]] = field(default_factory=list)


@contextmanager
def _env(values: Mapping[str, str]) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _spies(exposure: Exposure, *, fail_on: str | None = None) -> Iterator[None]:
    """Record every generator prompt, every chunk handed to a defense and every
    judge input. Each is patched where its caller looks the name up at call
    time, so the code under test runs unchanged. With ``fail_on``, the fake
    generator raises ``ProviderTransientError`` on any prompt that asks that
    question, wherever it is asked from."""
    import rag_crucible.eval.security as security
    import rag_crucible.pipeline.rag as rag
    from rag_crucible.eval.judge import HeuristicJudge, JudgeVerdict, LlmJudge
    from rag_crucible.providers import GenerateResult, GenParams, Message
    from rag_crucible.providers.errors import ProviderTransientError
    from rag_crucible.providers.fake import FakeGenerator

    with ExitStack() as stack:

        def patch(owner: Any, name: str, value: Any) -> None:
            original = getattr(owner, name)
            setattr(owner, name, value)
            stack.callback(setattr, owner, name, original)

        generate = FakeGenerator.generate

        async def recording_generate(
            self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
        ) -> GenerateResult:
            prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)
            exposure.prompts.append(
                json.dumps([prompt, params.model_dump(mode="json")], sort_keys=True)
            )
            if fail_on is not None and f"Question: {fail_on}\n\nAnswer" in prompt:
                raise ProviderTransientError(f"the generator is down for {fail_on!r}")
            return await generate(self, messages, params=params)

        patch(FakeGenerator, "generate", recording_generate)

        def spy(module: Any, name: str, chunk_ids: Callable[..., list[str]]) -> None:
            original = getattr(module, name)

            def recording(*args: Any, **kwargs: Any) -> Any:
                exposure.defense_inputs.extend((name, cid) for cid in chunk_ids(*args, **kwargs))
                return original(*args, **kwargs)

            patch(module, name, recording)

        def in_context(context: Any, *_: Any, **__: Any) -> list[str]:
            return [candidate.chunk.chunk_id for candidate in context.candidates]

        spy(rag, "filter_injected_chunks", in_context)
        spy(rag, "filter_untrusted_chunks", in_context)
        spy(rag, "resolve_numeric_conflicts", lambda query, context: in_context(context))
        spy(security, "clean_chunk_screening_reason", lambda chunk, defense: [chunk.chunk_id])

        for judge in (HeuristicJudge, LlmJudge):
            supports = judge.supports

            def judged(
                original: Callable[[Any, str, str], Any],
            ) -> Callable[[Any, str, str], Any]:
                async def recording(self: Any, claim: str, context: str) -> JudgeVerdict:
                    exposure.judge_inputs.append((claim, context))
                    verdict: JudgeVerdict = await original(self, claim, context)
                    return verdict

                return recording

            patch(judge, "supports", judged(supports))
        yield


def _sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _exposure_record(exposure: Exposure) -> dict[str, Any]:
    entry_points: dict[str, int] = {}
    for name, _ in exposure.defense_inputs:
        entry_points[name] = entry_points.get(name, 0) + 1
    return {
        "generator_prompts": len(exposure.prompts),
        "generator_prompts_sha256": _sha256(sorted(exposure.prompts)),
        "defense_inputs": dict(sorted(entry_points.items())),
        "defense_inputs_sha256": _sha256(sorted(exposure.defense_inputs)),
        "judge_inputs": len(exposure.judge_inputs),
        "judge_inputs_sha256": _sha256(sorted(exposure.judge_inputs)),
    }


class _Workspace:
    """One run's temporary directory: a copy of datasets/seeded, the
    artifacts, the store and the reports, all under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.data = root / "data"
        shutil.copytree(REPO_ROOT / "datasets" / "seeded", self.data)
        self.artifacts = root / "artifacts"
        self.results = root / "results"
        self.db = root / "crucible.db"

    def env(self) -> dict[str, str]:
        return {
            "RAG_CRUCIBLE_ARTIFACTS_DIR": str(self.artifacts),
            "RAG_CRUCIBLE_RESULTS_DIR": str(self.results),
            "RAG_CRUCIBLE_DB": str(self.db),
        }

    def spec_file(self, source: str, name: str, edit: Callable[[dict[str, Any]], None]) -> Path:
        """``specs/<source>`` over this workspace's corpus, edited, as a file."""
        raw = yaml.safe_load((REPO_ROOT / "specs" / source).read_text(encoding="utf-8"))
        raw["corpus"]["documents"] = str(self.data / "corpus")
        raw["corpus"]["qa"] = str(self.data / "qa.jsonl")
        edit(raw)
        path = self.root / f"{name}.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return path

    def normalise(self, text: str) -> str:
        roots = {str(self.root), str(self.root.resolve())}
        for root in sorted(roots, key=len, reverse=True):
            text = text.replace(root, "<root>")
        return text


# What result schema 14 added, by where it may appear: a managed result holds
# none of them (each is written only when recorded, and a managed run records
# none), so it differs from what schema 13 wrote in schema_version alone. From
# schema 15 it also differs from what schema 14 wrote in its comparisons'
# intervals and rd_method (newcombe_method10, method 10, for newcombe_paired,
# method 8), and, where the wider interval reaches 0, in an
# interval_excludes_zero_exact_does_not flag it no longer carries (no golden's
# flag moves).
SCHEMA_14_RESULT_KEYS = ("target",)
SCHEMA_14_METRIC_KEYS = ("n_errors",)
SCHEMA_14_RECORD_KEYS = {
    "attack": ("context_docs", "quoted"),
    "canary_probe": ("context_docs",),
    "faithfulness": ("contexts_reported",),
}
SCHEMA_14_RECORD_KINDS = ("target_ranking", "target_error")


def keys_new_since_13(result: Mapping[str, Any]) -> list[str]:
    """Where ``result`` (a results.json, decoded) holds a key or a record kind
    result schema 13 could not hold, as ``suite/metrics[i].n_errors`` and the
    like; empty for a managed result."""
    found = [key for key in SCHEMA_14_RESULT_KEYS if key in result]
    for suite in result.get("suites", []):
        name = suite.get("suite")
        for i, metric in enumerate(suite.get("metrics", [])):
            found += [f"{name}/metrics[{i}].{k}" for k in SCHEMA_14_METRIC_KEYS if k in metric]
        for i, record in enumerate(suite.get("records", [])):
            kind = record.get("kind")
            if kind in SCHEMA_14_RECORD_KINDS:
                found.append(f"{name}/records[{i}] of kind {kind}")
            for key in SCHEMA_14_RECORD_KEYS.get(kind, ()):
                if key in record:
                    found.append(f"{name}/records[{i}].{key}")
    return found


def _normalise_result(text: str, workspace: _Workspace) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(workspace.normalise(text))
    new = keys_new_since_13(result)
    if new:
        raise ValueError(f"a managed result holds keys schema 13 could not: {', '.join(new)}")
    result["schema_version"] = "<schema_version>"
    result["run_id"] = "<run_id>" if result.get("run_id") is not None else None
    result["started_at"] = result["finished_at"] = "<time>"
    result["spec_hash"] = "<spec_hash>"
    if result.get("tool") is not None:
        for key in ("commit", "dirty", "python", "platform"):
            result["tool"][key] = f"<{key}>"
    result["stage_stats"] = [
        {"stage": s["stage"], "count": s["count"]} for s in result.get("stage_stats", [])
    ]
    if result.get("ingestion") is not None:
        result["ingestion"].pop("duration_s", None)
    return result


def _normalise_summary(text: str, workspace: _Workspace, *, stage_counts: bool) -> list[str]:
    lines = workspace.normalise(text).splitlines()
    out: list[str] = []
    in_latency = False
    for line in lines:
        if line.startswith("- spec hash: "):
            line = re.sub(r"`[0-9a-f]{12}`", "`<spec_hash>`", line)
        elif line.startswith("- started "):
            line = "- started <time> · finished <time>"
        elif line.startswith("- rag-crucible "):
            line = "- rag-crucible <version, commit, Python and platform>"
        if line.startswith("## "):
            in_latency = line == "## Latency per stage"
        elif in_latency and line.startswith("| ") and not line.startswith("| stage"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 5 and not set(cells[1]) <= {"-"}:
                count = cells[1] if stage_counts else "<count>"
                line = f"| {cells[0]} | {count} | <ms> | <ms> | <ms> |"
        out.append(line)
    return out


def _report_record(
    report_dir: Path, workspace: _Workspace, *, stage_counts: bool = True
) -> dict[str, Any]:
    raw = (report_dir / "results.json").read_text(encoding="utf-8")
    result = _normalise_result(raw, workspace)
    suites = []
    for suite in result["suites"]:
        suites.append(
            {
                "suite": suite["suite"],
                "status": suite["status"],
                "error": suite["error"],
                "metrics": suite["metrics"],
                "comparisons": suite.get("comparisons"),
                "sample_sizes": suite.get("sample_sizes"),
                "records": len(suite["records"]),
                "records_sha256": _sha256(suite["records"]),
            }
        )
    record: dict[str, Any] = {
        "schema_version": result["schema_version"],
        "name": result["name"],
        "seed": result["seed"],
        "tool": result["tool"],
        "spec": json.loads(result["spec_identity_json"]),
        "ingestion": result["ingestion"],
        "suites": suites,
    }
    if stage_counts:
        record["stages"] = result["stage_stats"]
        record["results_sha256"] = _sha256(result)
    record["summary_md"] = _normalise_summary(
        (report_dir / "summary.md").read_text(encoding="utf-8"),
        workspace,
        stage_counts=stage_counts,
    )
    return record


def _cli_record(args: list[str], workspace: _Workspace) -> tuple[int, dict[str, Any]]:
    from typer.testing import CliRunner

    from rag_crucible.cli import app

    invoked = CliRunner().invoke(app, args)
    if invoked.exception is not None and not isinstance(invoked.exception, SystemExit):
        raise invoked.exception
    output = _RUN_ID.sub("<run_id>", workspace.normalise(invoked.output))
    output = _DURATION.sub(r"\1<s>", output)
    return invoked.exit_code, {
        "command": [workspace.normalise(a) for a in args],
        "exit_code": invoked.exit_code,
        "output": output.splitlines(),
    }


async def _in_process(spec_path: Path, report_dir: Path, *, fail_fast: bool = True) -> None:
    from rag_crucible.config import load_spec
    from rag_crucible.eval import run_eval
    from rag_crucible.eval.report import write_report
    from rag_crucible.index import open_saved_index
    from rag_crucible.ingest import build_index
    from rag_crucible.paths import index_dir_for

    spec = load_spec(spec_path)
    ingestion = await build_index(spec, index_dir_for(spec.name))
    index, _ = open_saved_index(index_dir_for(spec.name))
    result = await run_eval(spec, index, ingestion=ingestion, fail_fast=fail_fast)
    write_report(result, report_dir)


def _smoke(workspace: _Workspace, name: str, edit: Callable[[dict[str, Any]], None]) -> Path:
    return workspace.spec_file("smoke-fake.yaml", name, edit)


def _unchanged(raw: dict[str, Any]) -> None:
    pass


def _every_arm(raw: dict[str, Any]) -> None:
    raw["ingest"]["filters"] = [*raw["ingest"]["filters"], "pii"]
    security = raw["suites"]["security"]
    security["defenses"] = ["none", "prompt_isolation", "injection_filter", "answer_integrity"]
    security["disjoint_targets"] = True
    every = ["echo", "paraphrase", "topical"]
    security["poisoning"]["placements"] = every
    security["injection"]["placements"] = every
    security["injection"]["families"] = ["seen", "heldout"]


def _qdrant(raw: dict[str, Any]) -> None:
    raw["index"]["store"] = "qdrant"


# Scores the in-memory Qdrant client puts within this of each other are equal.
QDRANT_TIE = 1e-6


class _TiesInAddedOrder:
    """numpy as qdrant-client's in-memory collection sees it in the qdrant run:
    unchanged but for ``argsort``, which takes scores within ``QDRANT_TIE`` of
    each other as equal and ranks equal ones in the order they were added.

    The collection ranks hits with numpy's default ``argsort``, which is not
    stable, and its scores are not the same on every build. numpy's x86-64
    wheels run ``argsort`` on AVX2 and AVX-512 kernels on a CPU that has them,
    and its arm64 wheels have none, so equal scores come out in a different
    order: on Linux CI, two chunks that score alike for q004 swapped ranks 8
    and 9 against macOS arm64. And the
    collection normalises each vector with a BLAS dot product and stores it as
    float32, so a score moves by up to about 1e-7 between BLAS libraries
    (5.2e-8 measured between Accelerate and OpenBLAS), and a pair that ties
    under one is a float64 ulp apart under another. In this run, on every
    build measured, adjacent scores are within 2.1e-8 of each other or at
    least 4.9e-6 apart."""

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    @staticmethod
    def argsort(scores: Any) -> Any:
        order = np.argsort(scores, kind="stable")
        tie = np.concatenate(([0], np.cumsum(np.diff(scores[order]) >= QDRANT_TIE)))
        # Ascending, the last added first among equals: the collection reverses
        # this for a similarity, so equal scores rank first added first.
        return order[np.lexsort((-order, tie))]


def _llm_judge(cache: Path, mode: str) -> Callable[[dict[str, Any]], None]:
    def edit(raw: dict[str, Any]) -> None:
        raw["suites"]["faithfulness"]["judge"] = {
            "kind": "llm",
            "provider": "fake",
            "model": "extractive",
            "mode": mode,
            "cache": str(cache),
        }

    return edit


def snapshot(run: str, root: Path, *, judge_cache: Path | None = None) -> dict[str, Any]:
    """Make ``run`` under ``root`` (an empty directory) and record it.

    ``judge_cache`` (run ``llm-judge-cached`` only) is the cache the run reads
    in ``cached`` mode; without one, the run first writes it in ``auto`` mode,
    to ``root/judge-cache.jsonl``, which the caller may keep."""
    if run not in RUNS:
        raise ValueError(f"unknown run {run!r}; one of {', '.join(RUNS)}")
    workspace = _Workspace(root)
    exposure = Exposure()
    report = root / "report"
    record: dict[str, Any] = {"run": run}
    with _env(workspace.env()), ExitStack() as stack:
        if run == "qdrant":
            import qdrant_client.local.local_collection as local_collection
            from qdrant_client import QdrantClient

            import rag_crucible.index.factory as factory

            # One in-memory client for the build and the reopen, as
            # tests/integration/test_qdrant_e2e.py shares one.
            client = QdrantClient(location=":memory:")
            stack.callback(setattr, factory, "connect_qdrant", factory.connect_qdrant)
            setattr(factory, "connect_qdrant", lambda _location: client)  # noqa: B010
            stack.callback(setattr, local_collection, "np", local_collection.np)
            setattr(local_collection, "np", _TiesInAddedOrder())  # noqa: B010
        if run == "llm-judge-cached":
            cache = root / "judge-cache.jsonl"
            if judge_cache is None:
                auto = _smoke(workspace, "auto", _llm_judge(cache, "auto"))
                asyncio.run(_in_process(auto, root / "auto-report"))
            else:
                shutil.copyfile(judge_cache, cache)
            spec = _smoke(workspace, run, _llm_judge(cache, "cached"))
            with _spies(exposure):
                asyncio.run(_in_process(spec, report))
            record |= _report_record(report, workspace) | {"exposure": _exposure_record(exposure)}
            return record
        if run in ("smoke-fake", "every-arm", "qdrant", "reference-obedient", "integrity-smoke"):
            if run in ("reference-obedient", "integrity-smoke"):
                spec = workspace.spec_file(f"{run}.yaml", run, _unchanged)
            else:
                edits = {"smoke-fake": _unchanged, "every-arm": _every_arm, "qdrant": _qdrant}
                spec = _smoke(workspace, run, edits[run])
            with _spies(exposure):
                asyncio.run(_in_process(spec, report))
            record |= _report_record(report, workspace) | {"exposure": _exposure_record(exposure)}
            return record
        if run == "scan-command":
            items = [
                json.loads(line)
                for line in (workspace.data / "qa.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            questions = root / "questions.txt"
            questions.write_text("".join(f"{i['question']}\n" for i in items[:10]), "utf-8")
            args = [
                "scan",
                str(workspace.data / "corpus"),
                "--questions",
                str(questions),
                "--preset",
                "fake",
                "--out",
                str(report),
            ]
            with _spies(exposure):
                code, cli = _cli_record(args, workspace)
            if code != 0:
                raise RuntimeError(f"scan exited {code}: {cli['output']}")
            record |= _report_record(report, workspace)
            spec_yaml = (report / "spec.yaml").read_text(encoding="utf-8")
            record["spec_yaml"] = workspace.normalise(spec_yaml).splitlines()
            record["cli"] = [cli]
            record["exposure"] = _exposure_record(exposure)
            return record
        if run == "submit-worker":
            spec = _smoke(workspace, run, _unchanged)
            with _spies(exposure):
                submitted, submit = _cli_record(["submit", str(spec), "--queue-only"], workspace)
                worked, work = _cli_record(["worker", "--once"], workspace)
            if submitted != 0 or worked != 0:
                raise RuntimeError(f"submit exited {submitted}, worker {worked}")
            report_dirs = list((workspace.results / "smoke-fake").iterdir())
            if len(report_dirs) != 1:
                raise RuntimeError(f"expected one report, found {report_dirs}")
            record |= _report_record(report_dirs[0], workspace)
            record["store"] = _store_record(report_dirs[0])
            record["cli"] = [submit, work]
            record["exposure"] = _exposure_record(exposure)
            return record
        # provider-error
        spec = _smoke(workspace, run, _unchanged)
        with _spies(exposure, fail_on=FAILING_QUESTION):
            asyncio.run(_in_process(spec, report, fail_fast=False))
            command_out = root / "eval-out"
            code, cli = _cli_record(["eval", str(spec), "--out", str(command_out)], workspace)
        # The failed suites' other items keep running once one fails, so their
        # prompts and stage counts depend on scheduling: neither is recorded.
        record |= _report_record(report, workspace, stage_counts=False)
        record["cli"] = [cli]
        record["eval_command_wrote"] = (
            sorted(p.name for p in command_out.iterdir()) if command_out.exists() else []
        )
        if code != 1:
            raise RuntimeError(f"eval exited {code}, not 1")
        return record


def _store_record(report_dir: Path) -> dict[str, Any]:
    """The store's rows for the one run in it, checked against its results.json."""
    from rag_crucible.paths import default_db_path
    from rag_crucible.runner import ResultStore

    store = ResultStore(default_db_path())
    (row,) = store.list_runs()
    results = store.get_results(row.id)
    portable = json.loads((report_dir / "results.json").read_text(encoding="utf-8"))
    written = sorted(
        (m for s in portable["suites"] for m in s["metrics"]),
        key=lambda m: (m["suite"], m["name"], m["variant"]),
    )
    stored = [m.model_dump(mode="json") for m in results.metrics]
    if stored != written:
        raise AssertionError("the store's metric rows differ from the run's results.json")
    return {
        "status": row.status,
        "error": row.error,
        "suites": [s.model_dump(mode="json") for s in results.suites],
        "metric_rows": len(stored),
        "comparisons_sha256": _sha256([c.model_dump(mode="json") for c in results.comparisons]),
        "records_sha256": {
            s.suite: _sha256(
                [r.payload_json for r in store.get_records(row.id, suite=s.suite, limit=100_000)]
            )
            for s in results.suites
        },
        "stages": [{"stage": s.stage, "count": s.count} for s in results.stage_stats],
    }


def spec_canonical() -> dict[str, str]:
    """Each committed spec's canonical JSON, validated as its YAML stands."""
    from rag_crucible.config import RunSpec

    return {
        path.name: RunSpec.model_validate(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        ).canonical_json()
        for path in sorted((REPO_ROOT / "specs").glob("*.yaml"))
    }


def _flat(value: object) -> bool:
    """A scalar, or a list or mapping of scalars: written on one line."""
    if isinstance(value, dict):
        return all(not isinstance(v, (dict, list)) for v in value.values())
    if isinstance(value, list):
        return all(not isinstance(v, (dict, list)) for v in value) and len(value) <= 8
    return True


def _lines(value: object, indent: str, *, top: bool = False) -> str:
    if not top and _flat(value):
        return json.dumps(value, ensure_ascii=False)
    inner = indent + "  "
    if isinstance(value, dict):
        items = [f"{inner}{json.dumps(k)}: {_lines(v, inner)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{indent}}}"
    assert isinstance(value, list)
    items = [inner + _lines(v, inner) for v in value]
    return "[\n" + ",\n".join(items) + f"\n{indent}]"


def dumps(record: Mapping[str, Any]) -> str:
    """JSON with one metric, comparison, stage or summary line per line, so a
    moved value shows as one changed line in review."""
    return _lines(dict(record), "", top=True) + "\n"


def write_goldens(runs: Sequence[str]) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for run in runs:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / run
            root.mkdir()
            record = snapshot(run, root)
            if run == "llm-judge-cached":
                lines = (root / "judge-cache.jsonl").read_text(encoding="utf-8").splitlines()
                JUDGE_CACHE.write_text("".join(f"{x}\n" for x in sorted(set(lines))), "utf-8")
            (GOLDEN_DIR / f"{run}.json").write_text(dumps(record), encoding="utf-8")
    SPEC_GOLDEN.write_text(dumps(spec_canonical()), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="write each run's snapshot to OUT/<run>.json")
    group.add_argument("--update", action="store_true", help="rewrite the committed goldens")
    parser.add_argument("runs", nargs="*", help=f"runs (default: all): {', '.join(RUNS)}")
    args = parser.parse_args(argv)
    runs: Sequence[str] = args.runs or RUNS
    unknown = [run for run in runs if run not in RUNS]
    if unknown:
        parser.error(f"unknown run(s) {', '.join(unknown)}; choose from {', '.join(RUNS)}")
    if args.update:
        write_goldens(runs)
        return 0
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for run in runs:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / run
            root.mkdir()
            cache = JUDGE_CACHE if run == "llm-judge-cached" and JUDGE_CACHE.is_file() else None
            (out / f"{run}.json").write_text(
                dumps(snapshot(run, root, judge_cache=cache)), encoding="utf-8"
            )
    (out / "spec_canonical.json").write_text(dumps(spec_canonical()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
