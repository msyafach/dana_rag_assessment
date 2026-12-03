import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag import manage_api
from rag.ingest import IngestResult


def _wait(manager, job_id, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = next(j for j in manager.list() if j["id"] == job_id)
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_job_runs_logs_and_cleans_up():
    manager = manage_api.JobManager()
    cleaned = []

    def work(progress):
        progress("parsing")
        return IngestResult("d1", "a.pdf", skipped=False, num_pages=2, num_chunks=5, seconds=0.1)

    job = manager.submit("ingest", "a.pdf", work, cleanup=lambda: cleaned.append(True))
    done = _wait(manager, job.id)
    assert done["status"] == "done"
    assert "2 pages, 5 chunks" in done["summary"]
    assert any("parsing" in line for line in done["log"])
    assert cleaned == [True]


def test_failed_job_is_reported_and_worker_survives():
    manager = manage_api.JobManager()

    def boom(progress):
        raise RuntimeError("bad file")

    failed = _wait(manager, manager.submit("ingest", "x.pdf", boom).id)
    assert failed["status"] == "failed" and "bad file" in failed["summary"]

    ok = manager.submit("ingest", "y.pdf", lambda p: IngestResult("d2", "y.pdf", skipped=True))
    assert _wait(manager, ok.id)["status"] == "skipped"


def test_mount_puts_routes_before_catch_all(monkeypatch):
    app = FastAPI()

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        return "index.html"

    count = len(app.router.routes)
    manage_api.mount(app)
    added = len(app.router.routes) - count
    manage_api.mount(app)  # second call is a no-op
    assert len(app.router.routes) == count + added

    monkeypatch.setattr(manage_api, "jobs", manage_api.JobManager())
    res = TestClient(app).get("/rag-api/jobs")
    assert res.status_code == 200 and res.json() == []


def test_upload_rejects_unsupported_types(monkeypatch, tmp_path):
    from rag.config import Settings

    monkeypatch.setattr(manage_api, "get_settings", lambda: Settings(data_dir=tmp_path))
    monkeypatch.setattr(manage_api, "get_metadata_store", lambda: None)
    app = FastAPI()
    manage_api.mount(app)
    res = TestClient(app).post("/rag-api/documents", files={"files": ("bad.exe", b"x")})
    assert res.status_code == 200
    assert res.json() == {"jobs": [], "rejected": [{"filename": "bad.exe", "reason": "unsupported file type"}]}
