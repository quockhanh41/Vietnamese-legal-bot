"""Push runtime secrets from local .env to Modal Secret 'vietnamese-legal-bot-secrets'.
Secret values are never printed to stdout/logs.

Usage:
    .venv/bin/python scripts/push_modal_secrets.py
"""
import subprocess
import sys
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
SECRET_NAME = "vietnamese-legal-bot-secrets"

# Exclude localhost REDIS_URL so Modal skips local Redis cleanly (fail-open).
KEYS_TO_SYNC = [
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "GROQ_API_KEY",
    "GROQ_API_KEYS",
    "GEMINI_API_KEY",
    "GEMINI_API_KEYS",
    "OPENROUTER_API_KEY",
    "OPENROUTER_API_KEYS",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LLM_MODEL_CLASSIFY",
    "LLM_MODEL_QUERY_TRANSFORM",
    "LLM_MODEL_SIMPLE",
    "LLM_MODEL_COMPLEX",
    "LLM_MODEL_EVAL",
]


def main():
    vals = dotenv_values(ROOT / ".env")
    pairs = []
    synced_keys = []
    for k in KEYS_TO_SYNC:
        v = vals.get(k)
        if v:
            pairs.append(f"{k}={v}")
            synced_keys.append(k)

    # Include REDIS_URL only if it points to a remote Redis (not localhost)
    redis_url = vals.get("REDIS_URL", "")
    if redis_url and "localhost" not in redis_url and "127.0.0.1" not in redis_url:
        pairs.append(f"REDIS_URL={redis_url}")
        synced_keys.append("REDIS_URL")

    if not pairs:
        print("No secrets found in .env", file=sys.stderr)
        sys.exit(1)

    modal_bin = str(Path(sys.executable).parent / "modal")
    cmd = [modal_bin, "secret", "create", SECRET_NAME, "--force", *pairs]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Failed to create Modal secret:", res.stderr.strip(), file=sys.stderr)
        sys.exit(res.returncode)

    print(f"Synced {len(synced_keys)} keys to Modal Secret '{SECRET_NAME}': {synced_keys}")


if __name__ == "__main__":
    main()
