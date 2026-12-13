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


def test_ragas_doc_ids(monkeypatch):
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    pytest.importorskip("ragas", exc_type=ModuleNotFoundError)
    from evaluate import score_ids

    assert score_ids([("a", ["a", "b"]), ("c", [])]) == {
        "id_based_context_precision": 0.25, "id_based_context_recall": 0.5}
