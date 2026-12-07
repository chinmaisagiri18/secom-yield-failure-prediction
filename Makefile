.PHONY: setup data train monitor report tableau all sample test

setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

data:       ## download the UCI SECOM files to data/raw/
	python -m secom.data

train:      ## time-ordered CV, cost-based inspection policy, test evaluation -> results/
	python -m secom.train

monitor:    ## control charts for the top sensors -> results/spc_*.csv
	python -m secom.monitor

report:     ## figures + docs/findings.md
	python -m secom.report

tableau:
	python -m secom.export_tableau

all: data train monitor report tableau

sample:     ## offline run on the synthetic fixture
	python -m secom.train --raw tests/fixtures/secom_sample --out /tmp/secom_results

test:
	pytest -q
