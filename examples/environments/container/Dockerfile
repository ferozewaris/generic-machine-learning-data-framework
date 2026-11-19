FROM python:3.11.18-slim AS build
WORKDIR /build
COPY pyproject.toml README.md ./
COPY requirements/local.txt requirements/local.txt
COPY src src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -c requirements/local.txt '.[parquet,arima]'

FROM python:3.11.18-slim
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.title="gmldf local invocation" gmldf.profile="pandas-parquet-arima"
WORKDIR /work
USER 10001:10001
ENTRYPOINT ["python", "-m", "gmldf"]
