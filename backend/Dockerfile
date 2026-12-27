FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# System libraries needed by native Python packages and CPU inference.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies before copying source code for layer caching.
# Use CPU-only PyTorch to avoid downloading unnecessary CUDA libraries.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" \
    && python -m pip install --no-cache-dir -r requirements.txt

# Prepare writable data/cache locations for a non-root runtime.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/chroma_data /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app/chroma_data /home/appuser/.cache

COPY main.py rag.py schemas.py config.py test_api.py test_config.py test_corpus.py ./
COPY docs/ docs/

USER appuser
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
