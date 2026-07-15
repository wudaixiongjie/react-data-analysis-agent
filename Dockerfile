FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY data ./data
COPY outputs/.gitkeep ./outputs/.gitkeep

RUN mkdir -p outputs/runs outputs/evals outputs/web_uploads
RUN uv sync --frozen

EXPOSE 8501

CMD ["uv", "run", "streamlit", "run", "src/web_app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]