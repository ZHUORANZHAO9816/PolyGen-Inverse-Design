PYTHON ?= .venv/bin/python

.PHONY: setup check-device test phase0 smoke

setup:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e '.[dev]'

check-device:
	$(PYTHON) scripts/check_device.py

test:
	$(PYTHON) -m pytest -q

# Keep the gate sequential even when make is called with -j.
phase0:
	$(PYTHON) -m pip check
	$(PYTHON) scripts/check_device.py
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/check_device.py
	$(PYTHON) scripts/create_toy_data.py
	$(PYTHON) scripts/audit_dataset.py --input data/toy/toy_polymers.csv
	$(PYTHON) scripts/train_tokenizer.py
	$(PYTHON) -m pytest tests/test_dataset.py tests/test_tokenizer.py tests/test_model.py -q
	$(PYTHON) scripts/train_lm.py --config configs/smoke.yaml
	$(PYTHON) scripts/generate.py --checkpoint checkpoints/lm_smoke.pt --num-samples 20 --output results/generations/lm_smoke.csv
	$(PYTHON) scripts/train_predictor.py --config configs/predictor.yaml
	$(PYTHON) scripts/train_conditional.py --config configs/conditional_smoke.yaml
	$(PYTHON) scripts/generate.py --checkpoint checkpoints/conditional_smoke.pt --num-samples 20 --target Tg=150 --target Density=1.10 --output results/generations/smoke.csv
	$(PYTHON) scripts/evaluate_generation.py --input results/generations/smoke.csv --output results/tables/smoke_metrics.csv
	$(PYTHON) -m pytest -q

.PHONY: toy-lm toy-predictor toy-conditional toy-evaluate toy-all
toy-lm:
	$(PYTHON) scripts/train_lm.py --config configs/lm_m2.yaml
toy-predictor:
	$(PYTHON) scripts/train_predictor.py --config configs/predictor.yaml
toy-conditional:
	$(PYTHON) scripts/train_conditional.py --config configs/conditional_m2.yaml
toy-evaluate:
	$(PYTHON) scripts/generate.py --target Tg=150 --target Density=1.10 --num-samples 100
	$(PYTHON) scripts/evaluate_generation.py --input results/generations/run_001.csv
toy-all:
	$(MAKE) toy-lm
	$(MAKE) toy-predictor
	$(MAKE) toy-conditional
	$(MAKE) toy-evaluate

.PHONY: baselines ood
baselines:
	$(PYTHON) scripts/run_baselines.py
ood:
	$(PYTHON) scripts/run_ood.py

.PHONY: fetch-data real-data pi1m real-predictor real-conditional real-evaluate real-all
fetch-data:
	$(PYTHON) scripts/fetch_public_data.py
real-data:
	$(PYTHON) scripts/prepare_properties.py
	$(PYTHON) scripts/audit_dataset.py --input data/processed/real/properties.csv --output results/tables/real --prefix real
	$(PYTHON) scripts/prepare_pi1m.py --samples 10000 --exclude data/processed/real/properties.csv
pi1m:
	$(PYTHON) scripts/train_lm.py --config configs/pi1m.yaml
.PHONY: pi1m-50k real-conditional-50k pi1m-10k-steps real-conditional-10k-steps real-conditional-10k-bestprior compare-pretraining-scales
pi1m-50k:
	$(PYTHON) scripts/prepare_pi1m.py --samples 50000 --output data/processed/pi1m_50k --exclude data/processed/real/properties.csv
	$(PYTHON) scripts/train_lm.py --config configs/pi1m_50k.yaml
real-conditional-50k:
	$(PYTHON) scripts/train_conditional.py --config configs/real_conditional_50k.yaml
pi1m-10k-steps:
	$(PYTHON) scripts/train_lm.py --config configs/pi1m_10k_50epoch.yaml
real-conditional-10k-steps:
	$(PYTHON) scripts/train_conditional.py --config configs/real_conditional_10k_50epoch.yaml
real-conditional-10k-bestprior:
	$(PYTHON) scripts/train_conditional.py --config configs/real_conditional_10k_50epoch_bestprior.yaml
compare-pretraining-scales:
	$(PYTHON) scripts/compare_pretraining_scales.py
real-predictor:
	$(PYTHON) scripts/train_predictor.py --config configs/real_predictor.yaml
real-conditional:
	$(PYTHON) scripts/train_conditional.py --config configs/real_conditional.yaml
real-evaluate:
	$(PYTHON) scripts/generate.py --checkpoint checkpoints/real_conditional_best.pt --oracle-dir checkpoints/real_property_predictors --target Tg=150 --target Density=1.10 --num-samples 100 --output results/generations/real_001.csv
	$(PYTHON) scripts/evaluate_generation.py --input results/generations/real_001.csv --output results/tables/real_generation_metrics.csv
real-all:
	$(MAKE) real-data
	$(MAKE) pi1m
	$(MAKE) real-predictor
	$(MAKE) real-conditional
	$(MAKE) real-evaluate

.PHONY: multiview
multiview:
	$(PYTHON) scripts/train_multiview.py
.PHONY: multiview-compare
multiview-compare:
	$(PYTHON) scripts/compare_multiview.py

.PHONY: real-baselines real-ood real-research report full verify
real-baselines:
	$(PYTHON) scripts/run_baselines.py --config configs/real_experiments.yaml
real-ood:
	$(PYTHON) scripts/run_ood.py --config configs/real_ood.yaml
real-research:
	$(MAKE) real-baselines
	$(MAKE) real-ood
report:
	$(PYTHON) scripts/build_report.py
.PHONY: figures
figures:
	$(PYTHON) scripts/build_readme_figures.py
.PHONY: demo
demo:
	$(PYTHON) scripts/serve_demo.py
full:
	$(MAKE) smoke
	$(MAKE) toy-all
	$(MAKE) baselines
	$(MAKE) ood
	$(MAKE) fetch-data
	$(MAKE) real-all
	$(MAKE) real-research
	$(MAKE) multiview
	$(MAKE) multiview-compare
	$(MAKE) report
	$(MAKE) verify
verify:
	$(PYTHON) -m pytest -q
	$(PYTHON) scripts/check_project.py

.PHONY: decoding decoding-report
decoding:
	$(PYTHON) scripts/train_predictor.py --config configs/decoding_predictor.yaml
	$(PYTHON) scripts/compare_constraints.py --grid
	$(MAKE) decoding-report

decoding-report:
	$(PYTHON) scripts/report_decoding.py
