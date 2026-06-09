.PHONY: install dashboard test train train-full train-smoke

install:
	uv sync

dashboard:
	PYTHONPATH=. uv run streamlit run dashboard/app.py

test:
	uv run pytest tests/ -v

train:           ## dev run: 300 draws, 600 tune, 2 chains
	uv run python train.py

train-full:      ## production run: 500 draws, 1000 tune, 4 chains
	uv run python train.py --full

train-smoke:     ## tiny run to verify sampling works
	uv run python train.py --smoke
