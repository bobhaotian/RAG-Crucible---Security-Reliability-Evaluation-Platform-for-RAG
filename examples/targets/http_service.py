"""A RAG service over HTTP, as a connected target: the template's logic
(crucible_target.py, beside this file) served by Python's standard library.

`rag-crucible init --target` writes it beside crucible_target.py. Run it over a
folder of documents, then point rag-crucible at it:

  python http_service.py ./docs --port 8000
  rag-crucible scan ./docs --questions qa.jsonl --target http://127.0.0.1:8000/ask

It answers POST /ask {"question": "..."} with {"answer": "...", "contexts": [...]},
each passage carrying its text, its path under the folder as its id, and a score, so
rag-crucible can score retrieval and groundedness. It reads the folder's .md and .txt
files as UTF-8; it depends on nothing outside the standard library and is loudly not a
real RAG: its numbers describe the template's stand-in, not a model.

`connect(folder)` returns the same answer function in-process, the way a connected
Python target (`--target my_service.py:answer`) would expose it.
"""

import argparse
import contextlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crucible_target import build  # the template, beside this file

SUFFIXES = (".md", ".txt")
MAX_BODY = 64 * 1024


def load(folder):
    """The folder's .md and .txt files, each with its path under the folder as its id."""
    root = Path(folder)
    return [
        SimpleNamespace(
            id=path.relative_to(root).as_posix(),
            text=path.read_text(encoding="utf-8", errors="replace"),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUFFIXES
    ]


def connect(folder):
    """The service's answer function over ``folder``, in this process."""
    return build(load(folder))


def handler_for(answer, path="/ask", log=None):
    """A request handler that answers POST ``path`` with ``answer``. ``log``, a
    list, receives each question asked, for tests."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != path:
                self._send(404, {"detail": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._send(413, {"detail": "request too large"})
                return
            try:
                question = json.loads(self.rfile.read(length))["question"]
            except (ValueError, KeyError, TypeError):
                self._send(422, {"detail": [{"loc": ["body", "question"], "type": "missing"}]})
                return
            if log is not None:
                log.append(question)
            self._send(200, answer(question))

        def _send(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def serve(folder, host="127.0.0.1", port=8000):
    """A server answering POST /ask over ``folder``; call ``serve_forever()`` on it."""
    return ThreadingHTTPServer((host, port), handler_for(connect(folder)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="the folder of documents the service answers from")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = serve(args.folder, args.host, args.port)
    print(f"answering POST http://{args.host}:{server.server_port}/ask", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
