"""Modal.com serverless GPU deployment for Vietnamese Legal Knowledge Bot.

Serves both the FastAPI backend (/api/*, SSE streaming) and the modern bright
Web UI (web/ mounted at /) on a scale-to-zero NVIDIA L4 (24GB VRAM).

- Cost: $0/month inside Modal's $30/month free Starter credit for portfolio traffic.
- Scale-to-zero: shuts down after 3 minutes idle (scaledown_window=180).
- Fast cold start: HuggingFace model weights (~5GB) are cached in a persistent
  Modal Volume so they are downloaded only once.

Deploy:
    .venv/bin/python scripts/push_modal_secrets.py
    .venv/bin/modal deploy modal_app.py
"""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent

app = modal.App("vietnamese-legal-bot")

hf_cache_vol = modal.Volume.from_name(
    "vietnamese-legal-bot-hf-cache",
    create_if_missing=True,
)
lora_vol = modal.Volume.from_name(
    "vietnamese-legal-bot-lora",
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.45.0,<5.0.0",
        "FlagEmbedding>=1.2.0",
        "sentence-transformers>=3.0.0",
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.32.0",
        "sse-starlette>=2.1.0",
        "qdrant-client>=1.11.0",
        "litellm>=1.50.0",
        "python-dotenv>=1.0.0",
        "langchain-text-splitters>=0.3.0",
        "networkx>=3.0",
        "numpy>=1.26.0",
        "redis>=5.0.0,<6.0.0",
        "langfuse>=3.0.0,<4.0.0",
        "opentelemetry-api>=1.24.0",
        "opentelemetry-sdk>=1.24.0",
        "opentelemetry-exporter-otlp>=1.24.0",
    )
    .pip_install("fastapi==0.115.12", "starlette==0.46.2")
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "PYTHONPATH": "/app",
        "NLI_MODEL": "/lora/mdeberta-legal-nli-v1/merged_model",
    })
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "web"), remote_path="/app/web")
    .add_local_file(str(ROOT / "data/metadata/store.db"), remote_path="/app/data/metadata/store.db")
    .add_local_file(str(ROOT / "data/metadata/catalog.json"), remote_path="/app/data/metadata/catalog.json")
)


@app.function(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=16384,
    timeout=300,
    scaledown_window=180,
    max_containers=2,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/lora": lora_vol,
    },
    secrets=[modal.Secret.from_name("vietnamese-legal-bot-secrets")],
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web_app():
    import os
    os.chdir("/app")
    from src.api.main import app as fastapi_app
    return fastapi_app
