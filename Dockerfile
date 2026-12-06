FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY mcp_server ./mcp_server
COPY scripts ./scripts
COPY static ./static
COPY data/policies ./data/policies

# Build the search index at image build time so the first request is fast.
RUN python -m scripts.ingest

# data/state holds the SQLite files; docker-compose mounts a volume there.
RUN useradd --create-home appuser && mkdir -p /app/data/state && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
