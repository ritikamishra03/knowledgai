from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import main


def test_chat_interface(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setattr(main, "_library", main.Library(tmp_path, "hash"))
    with TestClient(main.app) as client:
        def in_process_request(method, url, *, timeout, **kwargs):
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", in_process_request)
        script = Path(__file__).resolve().parents[1] / "ui.py"
        page = AppTest.from_file(str(script), default_timeout=15).run()
        assert not page.exception
        assert page.chat_input[0].disabled
        client.post("/documents", files={"files": ("demo.txt", "Orion launches in June.")})
        page.run()
        page.chat_input[0].set_value("When does Orion launch?").run()
        assert not page.exception
        assert any("June" in field.value for field in page.text)
        assert any("demo.txt" in field.label for field in page.expander)
        next(b for b in page.button if b.label == "New conversation").click().run()
        assert not page.chat_message
