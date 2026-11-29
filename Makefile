PY := .venv/bin/python

.PHONY: hardware inspect data train tree iforest ae baselines evaluate bench bench-budget figures all

hardware:   ; $(PY) -m src.hardware
inspect:    ; $(PY) -m src.inspect_data
data:       ; $(PY) -m src.data
tree:       ; $(PY) -m src.train_supervised tree
baselines:  ; $(PY) -m src.train_supervised rf logreg
iforest:    ; $(PY) -m src.train_iforest
ae:         ; $(PY) -m src.train_ae
train: tree iforest ae baselines onnx
onnx:       ; $(PY) -m src.export_onnx
evaluate:   ; $(PY) -m src.evaluate
bench:      ; $(PY) -m src.benchmark --governor performance
bench-budget: ; $(PY) -m src.benchmark --budget --max-freq-mhz 1500 --repeats 1
ablation:   ; $(PY) -m src.ablation_artifacts
figures:    ; $(PY) -m src.pareto && $(PY) -m src.diagrams
all: hardware inspect data train bench figures
