FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CATALOG_HOST=0.0.0.0 \
    PORT=7860

COPY pyproject.toml README.md requirements.txt ./
COPY catalog_copilot ./catalog_copilot
COPY data ./data

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps .

EXPOSE 7860

CMD ["python", "-m", "catalog_copilot.app"]
