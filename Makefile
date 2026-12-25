PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: install ingest eval test lint run clean

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(VENV)/bin/activate  ## create venv and install the project with dev extras (CPU torch)
	$(BIN)/pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(BIN)/pip install -e ".[dev]"

ingest:  ## chunk + embed ./docs into ./data/chroma
	$(BIN)/python -m rag_eval.ingest ./docs

eval:  ## run the evaluation harness and write evals/results/
	$(BIN)/python -m rag_eval.evaluate evals/qa.jsonl

test:  ## run the test suite
	$(BIN)/pytest

lint:  ## ruff check + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

run:  ## start the API on :8000
	$(BIN)/uvicorn rag_eval.api:app --host 0.0.0.0 --port 8000

clean:  ## remove the vector store and caches (keeps the venv)
	rm -rf data/chroma .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
