FROM python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY app/requirements.txt .
RUN python -m pip install --no-cache-dir --no-compile -r requirements.txt
COPY app/ /app/
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/python","/app/client.py"]
