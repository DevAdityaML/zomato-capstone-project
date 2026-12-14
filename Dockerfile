# Zomato Order Intelligence Platform - API image (Part E task 2)
# Build:  docker build -t zomato-api .
# Run:    docker run --rm -p 8000:8000 zomato-api
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Dependencies first, so this layer is cached until requirements.txt changes.
# torch is installed from the CPU-only index first; the PyPI Linux wheel would pull in multi-gigabyte CUDA libraries.
COPY requirements.txt .
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Code, models and the small data files the service reads (restaurants.csv, help_center.json).
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/ data/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]