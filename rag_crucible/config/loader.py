"""YAML → RunSpec with errors that name the file and the offending field."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from rag_crucible.config.models import PolicyConfig, RunSpec


class SpecError(Exception):
    """A spec or policy file is missing, unreadable, or fails validation."""


def _read_mapping(path: Path, what: str) -> dict[str, object]:
    """The YAML mapping ``path`` holds; ``what`` names the file in the error
    for a missing one."""
    if not path.is_file():
        raise SpecError(f"{what} file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecError(f"{path} is not valid YAML: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SpecError(f"{path} is not UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise SpecError(f"{path} cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpecError(f"{path} must contain a YAML mapping at the top level")
    return raw


def _file_ref_against(ref: object, base: Path) -> object:
    """A relative file ref (``path/to/file.py:attr``) read against ``base``; a
    module ref, an absolute file ref or a value that is no ref, as it is."""
    if not isinstance(ref, str) or ":" not in ref:
        return ref
    left, attr = ref.strip().rsplit(":", 1)
    if not left.endswith(".py") or Path(left).is_absolute():
        return ref
    return f"{(base / left).resolve()}:{attr}"


def resolve_target_paths(target: dict[str, object], base: Path) -> dict[str, object]:
    """A target's file refs and ``app_dir``, relative to the spec's folder (or the
    folder of the YAML file ``scan --target`` names), made absolute as corpus
    paths are. Nothing is read or imported."""
    resolved = dict(target)
    for key in ("build", "defended", "load"):
        if key in resolved:
            resolved[key] = _file_ref_against(resolved[key], base)
    app_dir = resolved.get("app_dir")
    if isinstance(app_dir, str) and not Path(app_dir).is_absolute():
        resolved["app_dir"] = str((base / app_dir).resolve())
    return resolved


def _policy_against(policy: object, base: Path) -> object:
    """A ``policy`` block with a relative ``baseline.result`` read against
    ``base``; anything else in it, as it is, for the schema to judge."""
    if not isinstance(policy, dict):
        return policy
    baseline = policy.get("baseline")
    if not isinstance(baseline, dict) or not isinstance(baseline.get("result"), str):
        return policy
    result = Path(baseline["result"])
    if result.is_absolute():
        return policy
    return {**policy, "baseline": {**baseline, "result": (base / result).resolve()}}


def load_policy(path: Path) -> PolicyConfig:
    """The ``policy:`` block of a YAML file, for a run that is already done:
    a file that holds only that block, or a spec, whose other keys are not
    read. A baseline is resolved beside the file and pinned to the bytes it
    holds now, as ``load_spec`` pins a spec's, and a regression rule that
    budgets only an improvement is refused, as ``eval`` refuses it."""
    raw = _read_mapping(path, "policy")
    if raw.get("policy") is None:
        raise SpecError(
            f"{path} has no `policy:` block; its rules go under `policy:`, as they do in a spec"
        )
    try:
        policy = PolicyConfig.model_validate(_policy_against(raw["policy"], path.parent))
        policy = policy.with_baseline_digest()
        policy.require_budget_directions()
    except ValueError as exc:  # pydantic's ValidationError is one
        raise SpecError(f"invalid policy in {path}:\n{exc}") from exc
    return policy


def load_spec(path: Path) -> RunSpec:
    raw = _read_mapping(path, "spec")
    try:
        corpus = raw.get("corpus")
        if isinstance(corpus, dict):
            corpus = dict(corpus)
            for key in ("documents", "qa"):
                value = corpus.get(key)
                # A value that is no string (a number, a list) is the schema's to refuse.
                if isinstance(value, str) and not Path(value).is_absolute():
                    corpus[key] = (path.parent / value).resolve()
            raw = dict(raw)
            raw["corpus"] = corpus
        target = raw.get("target")
        if isinstance(target, dict):
            raw = dict(raw)
            raw["target"] = resolve_target_paths(target, path.parent)
        suites = raw.get("suites")
        if isinstance(suites, dict):
            faithfulness = suites.get("faithfulness")
            if isinstance(faithfulness, dict):
                judge = faithfulness.get("judge")
                if isinstance(judge, dict) and isinstance(judge.get("cache"), str):
                    judge = dict(judge)
                    cache = Path(judge["cache"])
                    if not cache.is_absolute():
                        judge["cache"] = (path.parent / cache).resolve()
                    faithfulness = dict(faithfulness)
                    faithfulness["judge"] = judge
                    suites = dict(suites)
                    suites["faithfulness"] = faithfulness
                    raw["suites"] = suites
        if "policy" in raw:
            raw = {**raw, "policy": _policy_against(raw["policy"], path.parent)}
        return RunSpec.model_validate(raw).with_content_digests()
    except (ValidationError, ValueError) as exc:
        raise SpecError(f"invalid spec {path}:\n{exc}") from exc
