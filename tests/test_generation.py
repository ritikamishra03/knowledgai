import os

import pytest

from app.answers import ask
from app.extraction import extract
from app.library import Library
from app.main import Question


@pytest.mark.skipif(os.getenv("RUN_GENERATION") != "1", reason="Downloads public model weights")
def test_real_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "flan")
    lib = Library(tmp_path, "hash")
    lib.add([extract("schedule.txt", b"Orion launches in June.")])
    response = ask(lib, Question(question="When does Orion launch?"))
    print(response)
    assert response["trace"]["mode"] == "generated"
    assert "june" in response["answer"].lower()
    assert response["citations"][0]["quote"] == "Orion launches in June."
    assert response["input_tokens"] > 0 and response["output_tokens"] > 0
    assert response["cost_usd"] == 0
