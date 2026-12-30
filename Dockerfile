# Small image that only serves the trained model (no training code dependencies).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY params.yaml .
COPY smarteta/ smarteta/
# The registry champion: python -m smarteta.registry add/promote/rollback
COPY models/deploy/ models/serving/
USER 1000
EXPOSE 8000
CMD ["uvicorn", "smarteta.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
