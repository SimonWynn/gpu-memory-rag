FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 XDG_RUNTIME_DIR=/tmp/rag-runtime
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list && apt-get update && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && python3 -m pip install --no-cache-dir transformers==4.51.3
WORKDIR /app
COPY gpu-memory-service.py rag.py rag_server.py /app/
COPY tiny-gpt2 /app/tiny-gpt2
RUN mkdir -p /data /tmp/rag-runtime && chmod 700 /tmp/rag-runtime
EXPOSE 8000
CMD ["python3", "-u", "/app/rag_server.py"]
