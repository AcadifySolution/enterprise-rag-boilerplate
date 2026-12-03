FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements*.txt ./
ARG INSTALL_PROVIDERS=false
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt \
    && if [ "$INSTALL_PROVIDERS" = "true" ]; then \
         pip install --no-cache-dir --prefix=/install -r requirements-providers.txt; \
       fi

FROM python:3.11-slim AS runner
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser app ./app
RUN mkdir /app/.data && chown appuser:appuser /app/.data
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
