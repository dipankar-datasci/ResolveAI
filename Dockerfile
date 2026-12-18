# CPU image for the quantized model. Build:  docker build -t resolveai .
# Run:  docker run -p 7860:7860 -v $PWD/models:/models \
#         -e RESOLVEAI_BACKEND=llamacpp -e RESOLVEAI_GGUF_PATH=/models/resolvelm-q4_k_m.gguf resolveai
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt requirements-gguf.txt ./
RUN pip install --no-cache-dir -r requirements-gguf.txt

COPY resolveai ./resolveai
COPY configs ./configs
COPY app.py ./

ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
