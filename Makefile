.PHONY: install dashboard test

install:
	uv sync

dashboard:
	PYTHONPATH=. uv run streamlit run dashboard/app.py

test:
	uv run pytest tests/ -v
