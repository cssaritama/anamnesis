FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=9696

WORKDIR /app

# libgomp1 is required by LightGBM & XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Lean serving dependencies (no notebook/matplotlib bloat in production image)
RUN pip install --upgrade pip && pip install \
    numpy==2.4.6 \
    pandas==2.3.3 \
    scipy==1.17.1 \
    scikit-learn==1.9.1 \
    lightgbm==4.7.0 \
    xgboost-cpu==3.2.0 \
    joblib==1.6.0 \
    fastapi==0.168.5 \
    uvicorn==0.54.0 \
    pydantic==2.14.4

COPY src/ ./src/
COPY predict.py ./predict.py
COPY model/ ./model/
COPY data/processed/atlas_results.json ./data/processed/atlas_results.json

RUN useradd --create-home --shell /bin/sh anamnesis \
    && chown -R anamnesis:anamnesis /app
USER anamnesis

EXPOSE 9696

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port=os.environ.get('PORT','9696'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}"]
