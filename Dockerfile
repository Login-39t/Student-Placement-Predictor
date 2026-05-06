FROM python:3.11-slim

# Build args
LABEL maintainer="PlaceAI" \
      description="Enterprise Student Placement Predictor"

# System dependencies for LightGBM / CatBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY --chown=appuser:appuser . .

# Create required directories
RUN mkdir -p models logs && chown -R appuser:appuser models logs

USER appuser

# Pre-train models (comment out if mounting pre-trained models)
# RUN python ml/train.py --fast

EXPOSE 5000

CMD ["gunicorn", "run:app", "--workers=4", "--bind=0.0.0.0:5000", "--timeout=120", "--access-logfile=-"]
