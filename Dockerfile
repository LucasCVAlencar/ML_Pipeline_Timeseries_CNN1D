FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md config.json ./
COPY main_pipeline.py model.py ./
COPY services ./services

RUN python -m pip install --no-cache-dir .

ENTRYPOINT ["python", "main_pipeline.py"]
CMD ["--config", "config.json"]
