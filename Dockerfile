FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY bpe_lab ./bpe_lab
COPY samples ./samples
COPY tests ./tests

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

CMD ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]
