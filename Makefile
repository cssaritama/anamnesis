.PHONY: help download data train figures notebook test serve docker-build docker-run

help:
	@echo "ANAMNESIS operational targets:"
	@echo "  make download      Download raw GFS Wave 2 CSV & verify SHA-256"
	@echo "  make data          Build clean codebook-verified Parquet panel"
	@echo "  make train         Train Onset & Recovery models + LOCO + artifacts"
	@echo "  make figures       Render 300 DPI editorial publication figures"
	@echo "  make notebook      Build & headlessly execute notebook.ipynb"
	@echo "  make test          Run automated pytest verification suite"
	@echo "  make serve         Run FastAPI service + web console on :9696"
	@echo "  make docker-build  Build production container image"
	@echo "  make docker-run    Run container on localhost:9696"

download:
	python src/download_data.py --include-codebook

data:
	python -m src.prepare_data

train:
	python train.py

figures:
	python -m src.generate_figures

notebook:
	python -m src.build_notebook

test:
	python -m pytest -v

serve:
	uvicorn predict:app --host 0.0.0.0 --port 9696

docker-build:
	docker build -t anamnesis:v1 .

docker-run:
	docker run --rm -p 9696:9696 --name anamnesis-api anamnesis:v1
