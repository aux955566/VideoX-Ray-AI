FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY backend ./backend
COPY frontend ./frontend
COPY models ./models

RUN pip install --upgrade pip \
    && pip install -e ".[web,pyav]" \
    && mkdir -p outputs uploads

EXPOSE 8501 8000

# Default entrypoint runs the Streamlit UI.
# Override with: `videoxray serve --host 0.0.0.0 --port 8000` for the FastAPI studio UI.
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
