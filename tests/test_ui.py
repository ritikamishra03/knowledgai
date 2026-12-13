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
        next(b for b in page.button if b.label == "Load sample library").click().run()
        assert len(main.library().documents()) == 10
        page.run()
        page.chat_input[0].set_value("When does Orion launch?").run()
        assert not page.exception
        assert any("June" in field.value for field in page.text)
        assert any("orion.txt" in field.label for field in page.expander)
        next(b for b in page.button if b.label == "New conversation").click().run()
        assert not page.chat_message


def test_library_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBRARY_TOKEN", "demo-access")
    monkeypatch.setattr(main, "_library", main.Library(tmp_path, "hash"))
    with TestClient(main.app) as client:
        def request(method, url, *, timeout, **kwargs):
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", request)
        script = Path(__file__).resolve().parents[1] / "ui.py"
        page = AppTest.from_file(str(script), default_timeout=15).run()
        assert not page.chat_input
        page.text_input[0].set_value("demo-access")
        page.button[0].click().run()
        assert page.chat_input and not page.exception
        next(b for b in page.button if b.label == "Lock library").click().run()
        assert not page.chat_input and not page.exception
