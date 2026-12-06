# syntax=docker/dockerfile:1
# Reproducible build: pinned base image tag + hash-locked wheels (no resolver at build time).
FROM python:3.14.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes --no-deps --only-binary=:all: -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# The image only builds if every invariant test passes.
RUN python -m pytest -o addopts="" -q -p no:cacheprovider

RUN useradd --create-home --uid 10001 pricer && mkdir -p /app/output && chown pricer /app/output
USER pricer

ENTRYPOINT ["python", "-m", "bondpricer"]
CMD ["demo", "--data", "data/sample", "--bonds", "20000", "--seed", "7", "--out", "output"]
