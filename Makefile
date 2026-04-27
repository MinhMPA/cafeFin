test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .
