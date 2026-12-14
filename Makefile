.PHONY: setup train eval live api dash sentinel test

PYTHON := $(shell if [ -x venv/bin/python ]; then echo venv/bin/python; else echo python3; fi)

setup:
	python3 -m venv venv
	venv/bin/python -m pip install --upgrade pip
	venv/bin/pip install -r requirements.txt

train:
	$(PYTHON) training/train.py

eval:
	$(PYTHON) training/evaluate.py

live:
	$(PYTHON) run_live.py --with-sentinel

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

dash:
	$(PYTHON) -m streamlit run dashboard/app.py

sentinel:
	$(PYTHON) run_sentinel.py

test:
	$(PYTHON) -m pytest -v
