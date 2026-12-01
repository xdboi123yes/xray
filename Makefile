.DEFAULT_GOAL := help

# Prefer the repo virtualenv so targets work without activating it.
BIN ?= $(if $(wildcard .venv/bin/python),.venv/bin/,)
PYTHON ?= $(BIN)python

# --- Setup ---
install:           ## Install requirements.txt and the editable tcrp package
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-build-isolation --no-deps

# --- Pipeline ---
splits:            ## Rebuild the patient-disjoint splits from Data_Entry_2017.csv (no images needed)
	$(PYTHON) -m scripts.preprocess --metadata-only

weights:           ## Download the released checkpoints and verify them against the manifest
	$(PYTHON) -m scripts.release_assets fetch

stage1:            ## Synthetic batches, the eight checkpoints, routing threshold (GPU + NIH images)
	$(PYTHON) -m scripts.run_stage1

stage2:            ## Calibration, every evaluation, statistics, figures, benchmark, provenance (GPU)
	$(PYTHON) -m scripts.run_stage2

figures:           ## Rebuild the manuscript figures from outputs/ (no GPU)
	$(PYTHON) -m scripts.build_figures

# --- Quality ---
test:              ## Run the test suite with coverage
	$(PYTHON) -m pytest tests/ --cov=tcrp

lint:              ## Ruff, mypy, import boundaries, English-only comments
	$(PYTHON) -m ruff check src/tcrp/ tests/ scripts/
	$(PYTHON) -m mypy --explicit-package-bases src/tcrp/ scripts/preprocess.py scripts/generate_synthetics.py \
	  scripts/train.py scripts/pipeline.py scripts/run_stage1.py scripts/release_assets.py \
	  scripts/run_stage2.py scripts/evaluate_tiered.py scripts/recompute_a13_single_pass.py scripts/evaluate_chexpert.py scripts/build_figures.py
	$(BIN)lint-imports
	$(PYTHON) -m scripts.check_comment_language

format:            ## Auto-format
	$(PYTHON) -m ruff format src/tcrp/ tests/ scripts/

# --- Paper ---
paper-deps:        ## Install the TeX Live packages the manuscript needs (TinyTeX or TeX Live, plus Ghostscript)
	tlmgr install $$(grep -v '^#' paper/texlive-packages.txt)
	@command -v gs >/dev/null || { echo "Ghostscript (gs) not found: brew install ghostscript, or apt-get install ghostscript"; exit 1; }

paper:             ## Build the clean and highlighted manuscripts
	sed 's/^\\newcommand{\\rev}\[1\]{#1}$$/\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}/' \
	  paper/manuscript_clean.tex > paper/manuscript_highlighted.tex
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_clean.tex manuscript_highlighted.tex

paper-preview:     ## Render the highlighted manuscript to outputs/paper_preview/page-NN.png (needs gs)
	@mkdir -p outputs/paper_preview
	rm -f outputs/paper_preview/page-*.png
	gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r80 -sOutputFile=outputs/paper_preview/page-%02d.png paper/manuscript_highlighted.pdf
	@echo "Pages in outputs/paper_preview/ (layout: footnotes, table placement, blue highlighting)"

clean:             ## Remove caches
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov

help:              ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

.PHONY: install splits weights stage1 stage2 figures test lint format paper-deps paper paper-preview clean help
