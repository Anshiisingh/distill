import pytest
from fastapi.testclient import TestClient

from app.server import create_app


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "t.db")


def test_a_job_goes_from_learning_to_live(db):
    web = TestClient(create_app(db, start={}))
    assert web.get("/api/jobs/expenses").json()["mode"] == "learning"
    view = web.post("/api/jobs/expenses/run", json={"count": 30}).json()
    assert view["mode"] == "shadow"
    assert any("pay_expenses" in line["text"] for line in view["code"])
    for _ in range(3):
        view = web.post("/api/jobs/expenses/run", json={"count": 40}).json()
    assert view["mode"] == "live"
    assert view["by_code"] > 0
    assert view["wrong_by_code"] == 0


def test_shows_where_a_limit_could_be(db):
    web = TestClient(create_app(db, start={}))
    view = web.post("/api/jobs/refunds/run", json={"count": 40}).json()
    amounts = next(s for s in view["scales"] if s["fact"] == "order['total']")
    assert amounts["low"] <= 5000 <= amounts["high"]


def test_a_restart_changes_nothing(db):
    one = TestClient(create_app(db, start={}))
    before = one.post("/api/jobs/rooms/run", json={"count": 60}).json()
    two = TestClient(create_app(db, start={}))
    assert two.get("/api/jobs/rooms").json() == before
    assert (
        two.post("/api/jobs/rooms/run", json={"count": 5}).json()
        == one.post("/api/jobs/rooms/run", json={"count": 5}).json()
    )


def test_unknown_jobs_and_bad_input(db):
    web = TestClient(create_app(db, start={}))
    assert web.get("/api/jobs/nope").status_code == 404
    assert web.post("/api/jobs/rooms/run", json={"count": 0}).status_code == 422
    assert web.post("/api/jobs/complaints/policy", json={"changed": True}).status_code == 409


def test_limits_and_headers(db, monkeypatch):
    web = TestClient(create_app(db, start={}))
    assert "frame-ancestors 'none'" in web.get("/api/jobs").headers["content-security-policy"]
    assert web.post("/api/jobs/rooms/run", content=b" " * 2000).status_code == 413
    assert web.post("/api/jobs/rooms/run", content=iter([b"{}"])).status_code == 413
    nan = web.post("/api/jobs/rooms/run", content='{"count": NaN}', headers={"content-type": "application/json"})
    assert nan.status_code == 422
    other = web.post("/api/jobs/rooms/reset", headers={"sec-fetch-site": "cross-site"})
    assert other.status_code == 403

    monkeypatch.setattr("app.server.MOST_RUNS", 10)
    assert web.post("/api/jobs/rooms/run", json={"count": 10}).status_code == 200
    assert web.post("/api/jobs/rooms/run", json={"count": 1}).status_code == 409
    assert web.post("/api/jobs/rooms/reset").status_code == 200
    assert web.post("/api/jobs/rooms/run", json={"count": 1}).status_code == 200
