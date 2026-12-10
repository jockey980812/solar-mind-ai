# One image for both services; docker-compose.yml picks the command.
# The database and trained models are not baked in: build them with the pipeline
# (see README) and mount data/ and models/ read-only.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# xgboost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .
ENV SOLARMIND_ROOT=/srv

# RAG corpus, dashboard and its theme
COPY docs ./docs
COPY app ./app
COPY .streamlit ./.streamlit

RUN useradd --create-home --uid 1000 solarmind
USER solarmind

EXPOSE 8000 8501
CMD ["uvicorn", "solarmind.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
