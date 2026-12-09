PY ?= python

.PHONY: setup download data features train tune evaluate export drift serve ui mlflow-ui lint format test all

setup:
	pip install -r requirements-dev.txt && pip install -e . && pre-commit install

download:
	for f in application_train bureau previous_application installments_payments; do \
		kaggle competitions download -c home-credit-default-risk -f $$f.csv -p data/raw -q || exit 1; \
	done
	cd data/raw && for z in *.zip; do [ -f "$$z" ] && unzip -o -q "$$z" && rm "$$z"; done; true

data:
	$(PY) -m creditlens.data.ingest && $(PY) -m creditlens.data.validate && $(PY) -m creditlens.data.split

features:
	$(PY) -m creditlens.features.sql_features

train:
	$(PY) -m creditlens.models.train

tune:
	$(PY) -m creditlens.models.tune

evaluate:
	$(PY) -m creditlens.models.final_eval

export:
	$(PY) -m creditlens.models.export

drift:
	$(PY) -m creditlens.monitoring.drift --current simulated

serve:
	uvicorn creditlens.api.main:app --reload --port 8080

ui:
	streamlit run app/streamlit_app.py

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

lint:
	ruff check . && black --check .

format:
	ruff check --fix . && black .

test:
	pytest -q --cov=src/creditlens --cov-report=term-missing

all: data features train tune evaluate export
