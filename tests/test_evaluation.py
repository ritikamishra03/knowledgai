import pytest


def test_judge_setup(monkeypatch):
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    ragas = pytest.importorskip("ragas", exc_type=ModuleNotFoundError)
    from evaluate import judge

    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("JUDGE_MODEL", "test")
    captured = {}
    monkeypatch.setattr(ragas, "evaluate", lambda **kwargs: captured.update(kwargs))
    judge([dict(user_input="When?", reference="June", response="June [1]",
                retrieved_contexts=["Orion launches in June."])])
    assert len(captured["dataset"]) == 1
    assert [metric.name for metric in captured["metrics"]] == ["faithfulness", "context_recall"]
