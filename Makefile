# rag-crucible — developer entrypoints
# Everything goes through uv; `make setup` once, then any target.

UV ?= uv
DEMO_SPEC ?= specs/demo.yaml
FAKE_SPEC ?= specs/smoke-fake.yaml
# Fresh runs land in the git-ignored artifacts/ tree. results/ holds the
# committed artifacts the docs cite; they are historical evidence and no target
# writes there (tests/unit/test_makefile.py).
DEMO_OUT ?= artifacts/results/demo
FAKE_OUT ?= artifacts/results/smoke-fake

.PHONY: setup lint format typecheck test test-local corpus corpus-large ingest demo demo-fake \
        serve worker compose-up dashboard dashboard-build clean help

setup: ## install all deps (incl. local-model, serve and plots extras + dev tools)
	$(UV) sync --extra local --extra serve --extra plots

lint: ## ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## auto-fix lint + formatting
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck: ## mypy --strict over rag_crucible/ and scripts/
	$(UV) run mypy

test: ## unit + integration tests (no model downloads)
	$(UV) run pytest -q

test-local: ## run only the tests that load real local models (make test runs the rest)
	$(UV) run pytest -q -m local_models

corpus: ## regenerate the seeded corpus + QA labels (deterministic)
	$(UV) run python scripts/generate_seeded_corpus.py --out datasets/seeded --seed 13

corpus-large: ## regenerate datasets/seeded-large, 258 numeric questions for n=100 attack runs (deterministic)
	$(UV) run python scripts/generate_seeded_corpus.py --out datasets/seeded-large --seed 13 --scale 5

ingest: ## build the demo index (local provider; downloads MiniLM on first run)
	$(UV) run rag-crucible ingest $(DEMO_SPEC)

demo: ## end-to-end: ingest + sample query + full evaluation with plots (local models) into artifacts/results/demo
	$(UV) run rag-crucible ingest $(DEMO_SPEC)
	$(UV) run rag-crucible query $(DEMO_SPEC) "What is the battery life of the AT-300 inspection drone?"
	$(UV) run rag-crucible eval $(DEMO_SPEC) --out $(DEMO_OUT)
	@echo "" && cat $(DEMO_OUT)/summary.md

demo-fake: ## same flow on the deterministic fake provider (instant, no downloads) into artifacts/results/smoke-fake
	$(UV) run rag-crucible ingest $(FAKE_SPEC)
	$(UV) run rag-crucible query $(FAKE_SPEC) "What is the battery life of the AT-300 inspection drone?"
	$(UV) run rag-crucible eval $(FAKE_SPEC) --out $(FAKE_OUT)
	@echo "" && cat $(FAKE_OUT)/summary.md

serve: ## start the API (live /query on the demo spec + run submission)
	$(UV) run rag-crucible serve --spec $(DEMO_SPEC)

worker: ## start the evaluation worker (claims submitted runs)
	$(UV) run rag-crucible worker

compose-up: ## API + worker + dashboard in containers (fake provider, zero downloads)
	docker compose up --build

dashboard: ## run the dashboard dev server (proxies to the API on :8000)
	cd dashboard && npm install && npm run dev

# The build goes into the package (git-ignored), where `rag-crucible serve`
# serves it at / and the wheel carries it. npm passes the flags after `--` to
# the build script's last command, `vite build`; vite.config.ts is unchanged.
# scripts/notices.mjs then writes the license notices of the third-party code
# the build holds, which the minified script drops, beside it.
dashboard-build: ## build the dashboard into rag_crucible/api/dashboard/, which serve and the wheel ship
	cd dashboard && npm ci && npm run build -- --outDir ../rag_crucible/api/dashboard --emptyOutDir \
		&& node scripts/notices.mjs ../rag_crucible/api/dashboard

clean: ## remove caches and run artifacts
	rm -rf artifacts .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} \;

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'
