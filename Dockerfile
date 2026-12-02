FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml requirements.lock ./
COPY ai_approval/ ./ai_approval/
RUN python -m pip install --no-cache-dir -c requirements.lock .

ENTRYPOINT ["python", "-m", "ai_approval"]
CMD ["--help"]
