FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean

COPY infra/api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt

RUN useradd --system --uid 10001 --no-create-home app

COPY --chown=10001:10001 src ./src
COPY --chown=10001:10001 params.yaml ./params.yaml
COPY --chown=10001:10001 data/processed/barrages_journaliers.csv ./data/processed/barrages_journaliers.csv
COPY --chown=10001:10001 reports/model_comparison.json ./reports/model_comparison.json
COPY --chown=10001:10001 models/comparison ./models/comparison

USER 10001:10001

EXPOSE 8001

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8001"]
