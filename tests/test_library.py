from fastapi.testclient import TestClient
import pytest

from app import main


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.delenv("LIBRARY_TOKEN", raising=False)
    monkeypatch.setattr(main, "_library", main.Library(tmp_path, "hash"))
    with TestClient(main.app) as client:
        yield client


def test_private_library(api, monkeypatch):
    monkeypatch.setenv("LIBRARY_TOKEN", "test-value")
    for path in ("/documents", "/sessions/test", "/health"):
        assert api.get(path).status_code == 401
    assert api.delete("/documents/demo").status_code == 401
    assert api.post("/ask", json={"question": "Orion"}).status_code == 401
    assert api.get("/documents", headers={"Authorization": "Bearer test-value"}).json() == []


def test_delete_purges_citations_and_preserves_other_answers(api):
    uploads = [("files", (name+".txt", f"{name} launches in June.")) for name in ("Nova", "Vega")]
    docs = api.post("/documents", files=uploads).json()["documents"]
    for name in ("Nova", "Vega"):
        result = api.post("/ask", json={"question": name, "session_id": "test"}).json()
        assert result["citations"][0]["filename"] == name + ".txt"
        if name == "Nova":
            old = result
    url = "/documents/" + docs[0]["document_id"]
    assert api.delete(url).json() == {"deleted_chunks": 1, "deleted_turns": 1}
    assert main.library().index.count() == 1
    assert api.delete(url).status_code == 404
    assert api.post("/search", json={"question": "Nova"}).json() == []
    assert not main.library().save("test", "Nova", old)
    assert [turn["question"] for turn in api.get("/sessions/test").json()] == ["Vega"]
    assert api.post("/documents", files=uploads).json()["added_chunks"] == 1
