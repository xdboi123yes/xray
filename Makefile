.DEFAULT_GOAL := help

# Prefer the repo virtualenv so targets work without activating it.
BIN ?= $(if $(wildcard .venv/bin/python),.venv/bin/,)
PYTHON ?= $(BIN)python
PAPER_DIRS := paper/mdpi/track_a_no_rerun paper/mdpi/track_b_rerun

# --- Setup ---
install:           ## Install runtime deps and editable tcrp package
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-build-isolation --no-deps

install-dev:       ## Install dev + test deps
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-build-isolation --no-deps
	$(BIN)pre-commit install

install-training:  ## Install full training deps
	$(PYTHON) -m pip install -r requirements-training.txt
	$(PYTHON) -m pip install -e . --no-build-isolation --no-deps

# --- Training ---
train-tier1:       ## Train MobileNetV2 Tier1
	$(PYTHON) -m scripts.train_tier1 --run-name Tier1_MobileNetV2

train-tier2:       ## Train EfficientNetB4 Tier2
	$(PYTHON) -m scripts.train_tier2 --backbone efficientnet_b4 --run-name Tier2_EfficientNet

train-tier2-ark:   ## Train Ark+ Tier2
	$(PYTHON) -m scripts.train_tier2 --backbone ark_plus --run-name Tier2_ArkPlus

# --- Evaluation ---
evaluate-nih:      ## Evaluate on NIH test set
	$(PYTHON) -m scripts.evaluate_tiered --dataset nih --run-name FinalEval_NIH

evaluate-chexpert: ## Cross-dataset zero-shot on CheXpert
	$(PYTHON) -m scripts.evaluate_chexpert --run-name FinalEval_CheXpert

ablation:          ## Run the ablation training/orchestration runs (A8/A9/A11/A12/A15, A13/A14)
	$(PYTHON) -m scripts.run_ablation --start A1 --end A15

evaluate-ablations: ## Compute genuine A1-A12,A15 test metrics from trained weights (needs GPU + NIH data)
	$(PYTHON) -m scripts.evaluate_ablation --all

ablation-table:    ## Compile outputs/results/ablation.json from the per-row evaluation JSONs
	$(PYTHON) -m scripts.build_ablation_json

stats:             ## Run statistical tests
	$(PYTHON) -m scripts.statistical_tests

benchmark:         ## Latency + memory + carbon
	$(PYTHON) -m scripts.benchmark_latency

# --- Synthetic ---
generate-synthetic: ## Generate multi-batch FID-gated SD synthetic dataset
	$(PYTHON) -m scripts.generate_synthetics --seed-scope all --batch-size 200 --num-variations 3 --strength 0.15 --fid-threshold 50.0 --resume --qualitative-grid-path outputs/figures/synthetic_quality_grid.png

# --- Export ---
export-onnx:       ## ONNX export + INT8 quantization
	$(PYTHON) -m scripts.export_onnx --model tier1
	$(PYTHON) -m scripts.export_onnx --model tier2 --quantize int8

# --- Quality ---
test:              ## Run all tests
	$(PYTHON) -m pytest tests/ -v --cov=tcrp --cov-report=html

test-unit:         ## Unit tests only
	$(PYTHON) -m pytest tests/unit -v

test-integration:  ## Integration tests
	$(PYTHON) -m pytest tests/integration -v

lint:              ## Lint code
	$(PYTHON) -m ruff check src/tcrp/ tests/ scripts/
	$(PYTHON) -m mypy src/tcrp/ scripts/generate_synthetics.py scripts/preprocess.py

format:            ## Auto-format
	$(PYTHON) -m ruff format src/tcrp/ tests/ scripts/

check-imports:     ## Verify architectural boundaries
	$(BIN)lint-imports

check-lang:        ## Verify code comments are English-only
	$(PYTHON) -m scripts.check_comment_language

# --- Paper / Figures ---
figures:           ## Generate all figures
	$(PYTHON) -m scripts.build_thesis_figures

paper-deps:        ## Install TeX Live packages for the MDPI manuscripts (needs TinyTeX or TeX Live, plus Ghostscript)
	tlmgr install $$(grep -v '^#' paper/mdpi/texlive-packages.txt)
	@command -v gs >/dev/null || { echo "Ghostscript (gs) not found: brew install ghostscript, or apt-get install ghostscript"; exit 1; }

paper:             ## Build clean and highlighted manuscripts for Track A (fallback) and Track B (rerun)
	for dir in $(PAPER_DIRS); do \
	  sed 's/^\\newcommand{\\rev}\[1\]{#1}$$/\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}/' \
	    $$dir/manuscript_clean.tex > $$dir/manuscript_highlighted.tex || exit 1; \
	  (cd $$dir && latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_clean.tex manuscript_highlighted.tex) || exit 1; \
	done

clean:            ## Remove caches
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov

help:              ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

.PHONY: install install-dev install-training train-tier1 train-tier2 train-tier2-ark \
        evaluate-nih evaluate-chexpert ablation evaluate-ablations ablation-table stats benchmark generate-synthetic \
        export-onnx test test-unit test-integration lint format check-imports check-lang \
        figures paper-deps paper clean help
