# CipherTutor AI — Local n8n Integration Guide

This guide explains how to run the local CipherTutor AI FastAPI server in WSL2, secure it with `X-API-Key`, connect to it from an **n8n Docker container** at `http://host.docker.internal:8000`, and stop it cleanly.

---

## 1. Environment & Secret Configuration

Create a local `.env.api` file (already listed in `.gitignore` so secrets are never committed):

```bash
cd /home/saksham/CipherTutor
cat <<'EOF' > .env.api
CIPHERTUTOR_API_KEY=replace-with-a-strong-random-key
EOF
chmod 600 .env.api
```

---

## 2. Starting the FastAPI Server

Load `.env.api` and start Uvicorn bound to `0.0.0.0:8000` (so the Docker bridge / `host.docker.internal` can reach WSL2):

```bash
cd /home/saksham/CipherTutor
set -a && source .env.api && set +a
/home/saksham/tf-gpu/bin/python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Startup behavior:
- Loads `checkpoints/pretrain/best/model.weights.h5` (`5,616,384` params), `tokenizer/tokenizer.model`, and the TF-IDF retrieval index **once** at startup via FastAPI `lifespan`.
- Fails immediately if the checkpoint, tokenizer, or chunks file is missing (never falls back to random weights).
- Configured for `--workers 1` (single-process GPU inference protected by a thread lock). Do **not** launch multiple Uvicorn workers on an 8 GB laptop GPU.

---

## 3. Stopping the API Server

- If running in the foreground: press **`Ctrl + C`**.
- If running in the background:
  ```bash
  pkill -f "uvicorn src.api.app:app"
  ```

---

## 4. Testing Locally & From n8n Docker

### Local WSL2 Tests
```bash
# 1. Health check (no auth required)
curl -s http://127.0.0.1:8000/health | jq .

# 2. Missing API key -> HTTP 401
curl -i -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How does HMAC work?"}'

# 3. Valid authenticated request -> HTTP 200
set -a && source .env.api && set +a
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${CIPHERTUTOR_API_KEY}" \
  -d '{
    "question": "How does HMAC work?",
    "max_new_tokens": 96,
    "retrieval_top_k": 3,
    "temperature": 0.8,
    "top_k": 40
  }' | jq .
```

### Docker-to-WSL Connectivity Test (from `n8n-ciphertut-n8n-1`)
```bash
docker exec n8n-ciphertut-n8n-1 node -e '
fetch("http://host.docker.internal:8000/health")
  .then(r => r.json())
  .then(d => console.log("HEALTH:", JSON.stringify(d)))
  .catch(e => { console.error(e); process.exit(1); });
'
```

---

## 5. Configuring the n8n HTTP Request Node

In your n8n workflow:
1. Add an **HTTP Request** node:
   - **Method**: `POST`
   - **URL**: `http://host.docker.internal:8000/chat`
   - **Authentication**: Generic Credential Type → **Header Auth** (or Send Headers):
     - Header Name: `X-API-Key`
     - Header Value: value of `CIPHERTUTOR_API_KEY` from `.env.api`
   - **Send Body**: `JSON`
     ```json
     {
       "question": "={{ $json.question }}",
       "max_new_tokens": 96,
       "retrieval_top_k": 3,
       "temperature": 0.8,
       "top_k": 40
     }
     ```
2. Expected JSON response fields:
   - `answer`: Generated continuation from CipherTutorGPT (`pretrained_only_no_sft`)
   - `sources`: Ranked TF-IDF passages with `source_title`, `chapter`, `section`, `book_page`, `pdf_page`, `citation`, `cosine_similarity`, and `excerpt`
   - `model_status`: `"pretrained_only_no_sft"`
   - `warning`: `"Experimental model. Verify generated answers against the cited sources."`

---

## 6. Local-Network Security Implications

- **Why `0.0.0.0:8000` is used**: Docker containers on Docker Desktop/WSL2 reach the host via `host.docker.internal`, which does not route to `127.0.0.1` inside WSL2 unless bound to `0.0.0.0`.
- **Risks of `0.0.0.0:8000`**:
  - Any container on the local machine or other local processes can reach port `8000`.
  - If WSL2 uses mirrored networking or Windows port forwarding/firewall rules are opened, devices on your local Wi-Fi/LAN could also reach port `8000`.
- **Mitigations implemented & recommended**:
  1. `POST /chat` fails closed (HTTP `401`) if `CIPHERTUTOR_API_KEY` is unset or `X-API-Key` does not match using constant-time `secrets.compare_digest`.
  2. Never commit `.env.api` (listed in `.gitignore`) and never echo `X-API-Key` in logs or responses.
  3. Keep Windows Defender Firewall blocking inbound external traffic on port `8000` from public/LAN networks, and do not expose port `8000` through tunnels (`ngrok`, Cloudflare Tunnel, router port-forwarding) without TLS and proper gateway auth.
