# Shard node image. Multi-arch base (python:3.13-slim has linux/arm64), so it builds natively on the GB10.
#   docker build -f node/Dockerfile -t ds-ai-node .
#   docker run --rm -p 8100:8000 -e NODE_ID=0 -e LAYOUT_DIR=/layout \
#       -v $PWD/data/full/configs/hybrid_N4:/layout:ro ds-ai-node
FROM python:3.13-slim

# libgomp1: faiss-cpu uses OpenMP. curl: healthcheck. iproute2: `tc netem` for fault injection
# (needs cap_add NET_ADMIN, set by experiments/cluster.py).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl iproute2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY node/requirements.txt node/requirements.txt
RUN pip install --no-cache-dir -r node/requirements.txt

# Only what the node needs: the FAISS helpers and the service.
COPY prep/__init__.py prep/indexes.py prep/transfer.py prep/
COPY node/ node/

ENV FAISS_THREADS=1 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=2s --retries=3 CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "--factory", "node.app:from_env", "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning"]
