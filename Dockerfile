FROM python:3.15-slim
WORKDIR /app
COPY README.md pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[api]" networkx
ENV GNNARQ_LIBS=networkx
EXPOSE 8000
USER nobody
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "gnnarq.api:app", "--host", "0.0.0.0", "--port", "8000"]
