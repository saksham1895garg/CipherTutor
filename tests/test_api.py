"""Automated tests for OOAD Tutor AI FastAPI server, security, GPU inference, and single-load lifecycle."""

from fastapi.testclient import TestClient
import pytest
import tensorflow as tf

from src.api.app import create_app


TEST_API_KEY = "test-ooad-tutor-secret-key"


@pytest.fixture(scope="module")
def api_client():
    mp = pytest.MonkeyPatch()
    mp.setenv("OOAD_TUTOR_API_KEY", TEST_API_KEY)
    app = create_app()
    with TestClient(app) as client:
        yield client, app
    mp.undo()


def test_startup_fails_if_checkpoint_missing(monkeypatch):
    monkeypatch.setenv("OOAD_TUTOR_CHECKPOINT_PATH", "checkpoints/does_not_exist.weights.h5")
    app = create_app()
    with pytest.raises(FileNotFoundError, match="Trained checkpoint not found"):
        with TestClient(app):
            pass


def test_health_endpoint(api_client):
    client, _ = api_client
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["project_name"] == "OOAD Tutor AI"
    assert data["api_running"] is True
    assert data["model_loaded"] is True
    assert data["tokenizer_loaded"] is True
    assert data["retrieval_index_loaded"] is True
    assert data["model_params"] == 5_616_384
    assert data["model_status"] == "pretrained_only_no_sft"


def test_chat_missing_api_key_returns_401(api_client):
    client, _ = api_client
    resp = client.post("/chat", json={"question": "What is the difference between aggregation and composition?"})
    assert resp.status_code == 401
    assert TEST_API_KEY not in resp.text


def test_chat_incorrect_api_key_returns_401(api_client):
    client, _ = api_client
    resp = client.post(
        "/chat",
        headers={"X-API-Key": "wrong-key"},
        json={"question": "What is the difference between aggregation and composition?"},
    )
    assert resp.status_code == 401
    assert TEST_API_KEY not in resp.text


def test_chat_fails_closed_if_server_key_unset(api_client, monkeypatch):
    client, _ = api_client
    monkeypatch.delenv("OOAD_TUTOR_API_KEY", raising=False)
    resp = client.post(
        "/chat",
        headers={"X-API-Key": ""},
        json={"question": "Explain inheritance with an example."},
    )
    assert resp.status_code == 401


def test_chat_invalid_questions_return_422(api_client):
    client, _ = api_client
    headers = {"X-API-Key": TEST_API_KEY}
    for bad_payload in [
        {"question": ""},
        {"question": "   \t\n  "},
        {},
        {"question": "What is class modeling?", "max_new_tokens": 999},
    ]:
        resp = client.post("/chat", headers=headers, json=bad_payload)
        assert resp.status_code == 422


def test_chat_valid_ooad_with_citations_and_gpu(api_client):
    client, app = api_client
    gpus = tf.config.list_physical_devices("GPU")
    assert len(gpus) >= 1
    out_tensor = app.state.model(tf.constant([[1, 2]], dtype=tf.int32), training=False)
    assert "GPU" in out_tensor.device

    resp = client.post(
        "/chat",
        headers={"X-API-Key": TEST_API_KEY},
        json={
            "question": "What is the difference between aggregation and composition?",
            "max_new_tokens": 24,
            "retrieval_top_k": 3,
            "temperature": 0.8,
            "top_k": 40,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["answer"], str) and len(data["answer"]) > 0
    assert data["model_status"] == "pretrained_only_no_sft"
    assert "Experimental pretrained-only OOAD Tutor AI" in data["warning"]
    assert len(data["sources"]) >= 1
    top_src = data["sources"][0]
    assert top_src["source_id"] == "blaha_rumbaugh_ooad_2e"
    assert "Book p" in top_src["citation"]


def test_repeated_requests_do_not_reload_model(api_client):
    client, app = api_client
    model_id_before = id(app.state.model)
    tok_id_before = id(app.state.tokenizer)
    ret_id_before = id(app.state.retriever)
    load_count_before = app.state.load_count

    headers = {"X-API-Key": TEST_API_KEY}
    for q in ["Explain inheritance with an example.", "What is domain analysis?"]:
        resp = client.post(
            "/chat",
            headers=headers,
            json={"question": q, "max_new_tokens": 12, "retrieval_top_k": 2},
        )
        assert resp.status_code == 200

    assert app.state.load_count == load_count_before == 1
    assert id(app.state.model) == model_id_before
    assert id(app.state.tokenizer) == tok_id_before
    assert id(app.state.retriever) == ret_id_before
