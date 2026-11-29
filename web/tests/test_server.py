from fastapi.testclient import TestClient

from web import server


client = TestClient(server.app)


def test_homepage_serves_web_interface():
    response = client.get("/")
    assert response.status_code == 200
    assert "AxiomForge" in response.text
    assert "/static/styles.css" in response.text


def test_health_endpoint_does_not_load_model(monkeypatch):
    monkeypatch.setattr(server, "_model", None)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is False


def test_solve_endpoint_returns_model_solution(monkeypatch):
    monkeypatch.setattr(server, "get_runtime", lambda: ("model", "tokenizer", "cpu"))
    monkeypatch.setattr(server, "solve", lambda *args, **kwargs: "The answer is 42.")

    response = client.post(
        "/api/solve",
        json={"problem": "What is 6 × 7?", "max_new_tokens": 128},
    )

    assert response.status_code == 200
    assert response.json()["solution"] == "The answer is 42."
    assert response.json()["model"] == server.BASE_MODEL


def test_solve_endpoint_rejects_blank_problem():
    response = client.post("/api/solve", json={"problem": "   "})
    assert response.status_code == 422


def test_solve_endpoint_rejects_too_many_tokens():
    response = client.post("/api/solve", json={"problem": "Prove this.", "max_new_tokens": 5000})
    assert response.status_code == 422


def test_solve_endpoint_reports_model_loading_failure(monkeypatch):
    def fail_to_load():
        raise OSError("adapter is missing")

    monkeypatch.setattr(server, "get_runtime", fail_to_load)
    response = client.post("/api/solve", json={"problem": "Find x."})

    assert response.status_code == 503
    assert "Model unavailable" in response.json()["detail"]
