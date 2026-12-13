FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH" UV_LINK_MODE=copy HOME=/home/app
COPY pyproject.toml uv.lock ./
ARG ML=false
RUN if [ "$ML" = true ]; then uv sync --frozen --no-dev --extra ml; else uv sync --frozen --no-dev; fi
RUN useradd -m app && mkdir /srv/data && chown app /srv/data
COPY app app
COPY examples examples
COPY ui.py ./
COPY .streamlit/config.toml .streamlit/config.toml
USER app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
