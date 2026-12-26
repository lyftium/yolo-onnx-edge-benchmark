.PHONY: precision-report precision-table test-precision test

PYTHON ?= python3

precision-report:
	PYTHONPATH=src $(PYTHON) -m yolo_edge_bench.precision_report --extra-records results/precision_modes_records.json --out results/precision_modes.json

precision-table:
	PYTHONPATH=src $(PYTHON) -m yolo_edge_bench.precision_report --extra-records results/precision_modes_records.json --markdown

test-precision:
	PYTHONPATH=src $(PYTHON) -m pytest -q tests/test_precision_modes.py tests/test_qat.py tests/test_precision_report.py tests/test_labelled.py

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q
