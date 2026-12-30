FROM python:3.11-slim

LABEL org.opencontainers.image.title="polyheb-audit" \
      org.opencontainers.image.version="3.0.0" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/sadays0923-tech/polyheb-audit"

WORKDIR /opt/polyheb-audit
COPY pyproject.toml README.md ./
COPY polyheb_audit ./polyheb_audit
COPY tests ./tests
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dev]" && \
    pytest -q

ENTRYPOINT ["polyheb-audit"]
CMD ["--help"]
