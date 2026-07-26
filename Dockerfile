FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/app/cache/huggingface
ENV TORCH_HOME=/app/cache/torch
ENV XDG_CACHE_HOME=/app/cache

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1 \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/requirements.txt

RUN mkdir -p /app/invoice_agent/eval_data /app/data /app/checkpoints /app/cache

COPY invoice_agent/__init__.py invoice_agent/config.py /app/invoice_agent/
COPY invoice_agent/db /app/invoice_agent/db
COPY invoice_agent/graph /app/invoice_agent/graph
COPY invoice_agent/helper /app/invoice_agent/helper
COPY invoice_agent/model /app/invoice_agent/model
COPY invoice_agent/nodes /app/invoice_agent/nodes
COPY invoice_agent/web /app/invoice_agent/web
COPY invoice_agent/eval_data/common_fields_by_type.json /app/invoice_agent/eval_data/common_fields_by_type.json

EXPOSE 5000

CMD ["python", "-m", "invoice_agent.web.app"]
