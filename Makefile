.PHONY: install test data validate demo eval-rules clean

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

data:
	python scripts/build_data.py --train-scenarios 1500 --seed 42

validate:
	python scripts/validate_data.py

demo:
	python app.py

eval-rules:
	python scripts/evaluate.py --backend rules --name rules_standin

clean:
	rm -rf outputs .pytest_cache data/processed/*.jsonl
