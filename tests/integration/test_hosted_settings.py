"""A run on a hosted model that refuses a request setting others take.

Newer models refuse ``max_tokens`` by name, or any temperature, and most of them
reason before they answer. A run on one used to end at its first call, with no
setting to change in the spec. The service here is a stand-in on 127.0.0.1 that
refuses in the words OpenAI's does; its answers are the fake provider's, and as a
judge it says YES."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.eval import EvalRunResult
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import ABOUT
from rag_crucible.eval.types import FaithfulnessRecord, SuiteResult
from rag_crucible.providers import GenParams, Message
from rag_crucible.providers.fake import FakeGenerator

from .test_eval_e2e import REPO_ROOT, _eval_spec

Body = dict[str, Any]
# What the service says to a request it refuses; None to one it answers.
Refusal = Callable[[Body], str | None]

NO_MAX_TOKENS = (
    "Unsupported parameter: 'max_tokens' is not supported with this model. Use "
    "'max_completion_tokens' instead."
)
NO_TEMPERATURE = (
    "Unsupported value: 'temperature' does not support 0.0 with this model. Only the default (1) "
    "value is supported."
)
NO_ROOM = (
    "Could not finish the message because max_tokens or model output limit was reached. Please "
    "try again with higher max_tokens."
)


def takes_everything(body: Body) -> str | None:
    return None


def refuses_max_tokens(body: Body) -> str | None:
    return NO_MAX_TOKENS if "max_tokens" in body else None


def refuses_temperature(body: Body) -> str | None:
    return NO_TEMPERATURE if "temperature" in body else None


def reasons(body: Body) -> str | None:
    """Refuses both, and spends 500 tokens on reasoning before its first word."""
    refused = refuses_max_tokens(body) or refuses_temperature(body)
    return refused or (NO_ROOM if body["max_completion_tokens"] <= 500 else None)


@dataclass
class Service:
    refusal: Refusal = takes_everything
    sent: list[Body] = field(default_factory=list)

    def settings(self) -> list[Body]:
        """What each request carried besides the model and the messages."""
        return [
            {name: value for name, value in body.items() if name not in ("model", "messages")}
            for body in self.sent
        ]

    def reply(self, body: Body) -> tuple[int, Body]:
        self.sent.append(body)
        refused = self.refusal(body)
        if refused is not None:
            return 400, {"error": {"message": refused, "type": "invalid_request_error"}}
        messages = [Message(**message) for message in body["messages"]]
        if messages[0].content.startswith("You judge whether a claim"):
            text = "YES"
        else:
            text = asyncio.run(FakeGenerator().generate(messages, params=GenParams())).text
        return 200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    stand_in = Service()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            length = int(self.headers["Content-Length"])
            status, reply = stand_in.reply(json.loads(self.rfile.read(length)))
            body = json.dumps(reply).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "none-needed")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    try:
        yield stand_in
    finally:
        server.shutdown()
        server.server_close()


@dataclass
class Bench:
    """Runs ``rag-crucible eval`` on a spec whose generator, or judge, is the service."""

    corpus: Path
    folder: Path

    def eval(
        self,
        *,
        generator: Body | None = None,
        judge: Body | None = None,
        suites: tuple[str, ...] = ("retrieval", "faithfulness"),
    ) -> Result:
        raw = _eval_spec(self.corpus, self.folder).model_dump(mode="json")
        raw["suites"] = {name: raw["suites"][name] for name in suites}
        hosted = {"provider": "openai", "model": "a-model"}
        if generator is not None:
            raw["pipeline"]["generator"] = hosted | generator
        if judge is not None:
            llm = {"kind": "llm", "mode": "live"}
            whole = "kind" in judge  # one copied from a page, to be taken as it stands
            raw["suites"]["faithfulness"]["judge"] = judge if whole else llm | hosted | judge
        path = self.folder / "spec.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        indexed = CliRunner().invoke(app, ["ingest", str(path)])
        assert indexed.exit_code == 0, indexed.output
        return CliRunner().invoke(app, ["eval", str(path), "--out", str(self.folder / "out")])

    @property
    def result(self) -> EvalRunResult:
        return load_result_json((self.folder / "out" / "results.json").read_text("utf-8"))

    @property
    def faithfulness(self) -> SuiteResult:
        return next(s for s in self.result.suites if s.suite == "faithfulness")

    @property
    def summary(self) -> str:
        return (self.folder / "out" / "summary.md").read_text("utf-8")


@pytest.fixture
def bench(tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    return Bench(tiny_corpus, tmp_path)


def test_a_service_that_takes_every_setting_is_sent_the_same_requests_as_before(
    service: Service, bench: Bench
) -> None:
    done = bench.eval(generator={}, judge={})
    assert done.exit_code == 0, done.output
    warmup, *rest = service.settings()
    assert warmup == {"temperature": 0.0, "max_tokens": 1}
    question = {"temperature": 0.0, "max_tokens": 512, "seed": 42}
    judgment = {"temperature": 0.0, "max_tokens": 8, "seed": 42}
    assert rest.count(question) == 3 and rest.count(judgment) == len(rest) - 3 > 0
    assert bench.result.request_settings == {"generator": question, "judge": judgment}
    header = bench.summary.partition(f"\n## {ABOUT}\n")[2].partition("\n## ")[0]
    assert "- spec hash: " in header
    assert "- generator:" not in header and "- judge:" not in header


def test_a_run_that_asked_its_hosted_model_nothing_records_nothing_sent(
    service: Service, bench: Bench
) -> None:
    done = bench.eval(generator={}, suites=("retrieval",))
    assert done.exit_code == 0, done.output
    assert service.sent == [] and bench.result.request_settings is None


def test_a_model_that_refuses_max_tokens_completes_a_run(service: Service, bench: Bench) -> None:
    service.refusal = refuses_max_tokens
    done = bench.eval(generator={})
    assert done.exit_code == 0, done.output
    assert bench.faithfulness.status == "succeeded"

    # Refused once, in the warmup, and never sent again.
    refused, again, *questions = service.settings()
    assert refused == {"temperature": 0.0, "max_tokens": 1}
    assert again == {"temperature": 0.0, "max_completion_tokens": 1}
    sent = {"temperature": 0.0, "max_completion_tokens": 512, "seed": 42}
    assert questions == [sent] * 3
    assert bench.result.request_settings == {"generator": sent}
    assert (
        "- generator: the token limit (512) was sent as `max_completion_tokens`, which also "
        "counts what the model reasons\n"
    ) in bench.summary


def test_a_model_that_refuses_the_temperature_stops_the_run_until_the_spec_leaves_it_out(
    service: Service, bench: Bench
) -> None:
    service.refusal = refuses_temperature
    stopped = bench.eval(generator={})
    assert stopped.exit_code == 1
    assert len(service.sent) == 1, "no question was asked"
    assert not (bench.folder / "out").exists()
    last = stopped.output.splitlines()[-1]
    assert last.startswith(
        "error: a-model does not take temperature 0.0. To leave the temperature out, write "
        "`temperature: null` under `pipeline.generator`. openai rejected the request (400): "
    )
    assert "does not support 0.0 with this model" in last
    assert "Traceback" not in stopped.output

    done = bench.eval(generator={"temperature": None})
    assert done.exit_code == 0, done.output
    assert service.settings()[1:] == [{"max_tokens": 1}, *[{"max_tokens": 512, "seed": 42}] * 3]
    assert bench.result.request_settings == {"generator": {"max_tokens": 512, "seed": 42}}
    assert (
        "- generator: no temperature was sent, so the model's own default applied and another run "
        "may answer differently\n"
    ) in bench.summary


def test_a_reasoning_model_answers_and_judges_with_a_limit_that_leaves_it_room(
    service: Service, bench: Bench
) -> None:
    """With the settings docs/providers.md gives for one, read from the page."""
    page = (REPO_ROOT / "docs" / "providers.md").read_text("utf-8")
    section = page.split("## Models that reason before they answer\n")[1]
    block = section.split("```yaml\n")[1].split("```")[0]
    documented = yaml.safe_load(block.replace("<your model>", "a-model"))

    service.refusal = reasons
    settings = {
        "generator": documented["pipeline"]["generator"],
        "judge": documented["suites"]["faithfulness"]["judge"],
    }
    done = bench.eval(**settings)
    assert done.exit_code == 0, done.output
    assert bench.result.request_settings == {
        "generator": {"max_completion_tokens": 4096, "seed": 42},
        "judge": {"max_completion_tokens": 2000, "seed": 42},
    }
    records = [r for r in bench.faithfulness.records if isinstance(r, FaithfulnessRecord)]
    claims = [claim for record in records for claim in record.claims]
    assert claims and all(claim.parse_ok for claim in claims)
    assert "neither YES nor NO" not in bench.summary

    # Its verdicts are kept next to the spec, and a second run does not ask for them.
    assert (bench.folder / "judgments.jsonl").is_file()
    assert any("YES or NO" in json.dumps(body) for body in service.sent)
    service.sent.clear()
    again = bench.eval(**settings)
    assert again.exit_code == 0, again.output
    assert service.sent
    assert not any("YES or NO" in json.dumps(body) for body in service.sent)


def test_a_judge_with_no_room_for_a_verdict_fails_its_suite_and_names_the_limit(
    service: Service, bench: Bench
) -> None:
    """Every one of its verdicts would be the heuristic judge's, and was cached
    and reported as its own."""
    service.refusal = reasons
    done = bench.eval(judge={"temperature": None})
    assert done.exit_code == 1, done.output
    said = " ".join(done.output.split())
    assert "replies was YES or NO: the model reached its token limit (judge.max_tokens)" in said
    assert "Traceback" not in done.output
