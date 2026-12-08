FROM python:3.11-slim

ARG GIT_COMMIT=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    GIT_COMMIT=${GIT_COMMIT} \
    MODEL_DIR=/app/api/models

WORKDIR /app

# Install CPU-only PyTorch first to avoid pulling CUDA wheels, then API dependencies
COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/api/requirements.txt

# Copy FastAPI application and minimal shared cleaning module
COPY api/ /app/api/
COPY ml/src/__init__.py /app/ml/src/__init__.py
COPY ml/src/data/__init__.py /app/ml/src/data/__init__.py
COPY ml/src/data/cleaning.py /app/ml/src/data/cleaning.py
RUN touch /app/ml/__init__.py

# Bake model artifacts into the image
COPY api/models/ /app/api/models/

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.app.main:app --host 0.0.0.0 --port ${PORT}"]

