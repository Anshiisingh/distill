FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock README.md ./
COPY distill ./distill
COPY app ./app
COPY bench ./bench
RUN uv sync --frozen --no-dev
COPY results ./results
COPY --from=web /web/out ./web/out
RUN useradd --create-home clerk && mkdir /data && chown clerk /data
USER clerk
ENV DISTILL_DB=/data/distill.db
EXPOSE 8000
CMD ["/srv/.venv/bin/uvicorn", "app.server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
