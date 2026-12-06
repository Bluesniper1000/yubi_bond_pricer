IMAGE ?= yubi-bondpricer
PY ?= python

.PHONY: run build test bench local-test local-run

## One command: build (runs the invariant suite) and run end to end on sample + generated data
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest -o addopts="" -q -p no:cacheprovider

bench: build
	docker run --rm $(IMAGE) demo --bonds 100000 --out output

local-test:
	$(PY) -m pytest

local-run:
	PYTHONPATH=src $(PY) -m bondpricer demo --data data/sample --out output
