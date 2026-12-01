# OOAD Tutor AI — Local n8n Integration Guide

This guide explains how to run the local **OOAD Tutor AI** FastAPI server in WSL2, secure it with `X-API-Key`, connect to it from an **n8n Docker container** at `http://host.docker.internal:8000`, and stop it cleanly.

---

## 1. Environment & Secret Configuration

Create or update your local `.env.api` file (listed in `.gitignore` so secrets are never committed):

```bash
cd /home/saksham/CipherTutor
cat <<'EOF' > .env.api
OOAD_TUTOR_API_KEY=replace-with-a-strong-random-key
EOF
chmod 600 .env.api
```

Never commit `.env.api` or expose the key in logs, screenshots, or documentation.

---

## 2. Starting the FastAPI Server

Load `.env.api` and start Uvicorn bound to `0.0.0.0:8000` (so Docker's `host.docker.internal` can reach WSL2):

```bash
cd /home/saksham/CipherTutor
set -a && source .env.api && set +a
/home/saksham/tf-gpu/bin/python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Startup behavior:
- Loads `checkpoints/pretrain/best/model.weights.h5` (`5,616,384` params, trained from scratch on Blaha & Rumbaugh's OOAD textbook), `tokenizer/tokenizer.model`, and the OOAD TF-IDF retrieval index **once** via FastAPI `lifespan`.
- Fails immediately if the checkpoint, tokenizer, or chunks file is missing (never falls back to random weights).
- Run single-worker (`--workers 1`) so GPU inference remains serialized under `app.state.inference_lock`.

---

## 3. Stopping the API Server

- Foreground: press **`Ctrl + C`**.
- Background:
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
  -d '{"question": "Explain inheritance with an example."}'

# 3. Valid authenticated request -> HTTP 200
set -a && source .env.api && set +a
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${OOAD_TUTOR_API_KEY}" \
  -d '{
    "question": "What is the difference between aggregation and composition?",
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

## 5. Configuring the n8n Workflow & Credentials

Because we preserve your Docker Compose setup and n8n database untouched, update the following items manually in the n8n UI:

1. **n8n Workflow Title**: `OOAD Tutor AI`
2. **Header Auth Credential**:
   - Open **Credentials** → your Header Auth credential used by the HTTP Request node.
   - Header Name: `X-API-Key`
   - Header Value: paste the value of `OOAD_TUTOR_API_KEY` from `.env.api`.
3. **HTTP Request Node** (keep existing contract):
   - **Method**: `POST`
   - **URL**: `http://host.docker.internal:8000/chat`
   - **JSON Body**:
     ```json
     {
       "question": "={{ $json.question }}",
       "max_new_tokens": 96,
       "retrieval_top_k": 3,
       "temperature": 0.8,
       "top_k": 40
     }
     ```
4. **Chat Trigger / Welcome Presentation Text**:
   - **Chatbot Description**: `An AI Learning Assistant for Object-Oriented Analysis and Design (grounded in Object-Oriented Modeling and Design with UML, 2nd Edition by Michael Blaha and James Rumbaugh).`
   - **Chat Welcome Message**:
     `Welcome to OOAD Tutor AI! Ask questions about object orientation, class, state, and interaction modeling, system design, or class design. Note: The model is currently experimental (pretrained_only_no_sft) — always verify answers against the cited textbook pages.`
   - **Suggested Example Questions**:
     - `Explain inheritance with an example.`
     - `What are class, state and interaction models?`
     - `Explain aggregation and composition.`
     - `What is a sequence diagram?`
     - `What is domain analysis?`

---

## 6. Local-Network Security Implications

- Binding `0.0.0.0:8000` is required so the n8n Docker container can reach WSL2 via `host.docker.internal`.
- `POST /chat` fails closed (HTTP `401`) if `OOAD_TUTOR_API_KEY` is unset or `X-API-Key` fails `secrets.compare_digest`.
- Keep Windows Defender Firewall blocking public/LAN inbound traffic on port `8000`, and never expose port `8000` publicly without TLS and gateway authentication.
