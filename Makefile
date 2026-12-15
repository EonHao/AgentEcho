.PHONY: install test paper

install:  ## everything: core, tests, latent protocols, figures
	uv venv --python 3.12
	uv pip install -e ".[dev,latent,paper]"

test:     ## mock model and tiny random checkpoints; no API calls
	python -m pytest -q

paper:    ## every table and figure of the paper from paper/data/ into paper/out/
	cd paper && python make_tables.py && python make_figures.py
