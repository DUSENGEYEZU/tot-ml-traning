# The risk service as a container image (optional part of Lab 8; needs Docker Desktop).
#
#   docker build -t risk-service .
#   docker run --rm -p 8000:8000 risk-service
#
FROM python:3.11-slim
WORKDIR /service
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY app3_validated.py app4_batch.py local_docs.py ./
COPY static ./static
COPY models ./models
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app4_batch:app", "--host", "0.0.0.0", "--port", "8000"]
