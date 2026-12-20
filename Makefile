.PHONY: lint test dvc-dag serve load-test

lint:
	ruff check .

test:
	pytest -v

dvc-dag:
	dvc dag

serve:
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000

load-test:
	locust -f tests/load/locustfile.py --host http://localhost:8000
