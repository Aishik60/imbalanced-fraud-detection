CONFIG ?= configs/default.yaml

.PHONY: help install install-cpu data benchmark main ratio temporal analyze quick smoke test lint format clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-11s %s\n", $$1, $$2}'

install:  ## Install the package with dev extras
	pip install -e ".[dev]"

install-cpu:  ## Same, with the small CPU-only PyTorch wheel
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"

data:  ## Download creditcard.csv into data/
	fraudbench download -c $(CONFIG)

benchmark:  ## Everything: all experiments + analysis (resumable; hours on a laptop CPU)
	fraudbench all -c $(CONFIG)

main:  ## Main strategy x model experiment only
	fraudbench run -e main -c $(CONFIG)

ratio:  ## Resampling-ratio sensitivity experiment
	fraudbench run -e ratio -c $(CONFIG)

temporal:  ## Random vs temporal split experiment
	fraudbench run -e temporal -c $(CONFIG)

analyze:  ## Figures and tables from saved results
	fraudbench analyze -c $(CONFIG)

quick:  ## About a minute on a 30k-row sample
	fraudbench all -c configs/quick.yaml

smoke:  ## Seconds, on synthetic data
	fraudbench synthetic -c configs/smoke_test.yaml
	fraudbench all -c configs/smoke_test.yaml

test:  ## Run the test suite
	pytest -q

lint:  ## Lint and check formatting
	ruff check .
	ruff format --check .

format:  ## Auto-format
	ruff check --fix .
	ruff format .

clean:  ## Remove caches and raw predictions (keeps summary results and figures)
	rm -rf results/raw results/quick results/smoke .pytest_cache .ruff_cache
