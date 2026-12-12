"""Optional, network-free integration check for the Sentence Transformers adapter."""
import pytest

from app.extraction import extract
from app.library import Library
from app.main import Question


def test_transformer_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("sentence_transformers", exc_type=ModuleNotFoundError)
    from transformers import BertConfig, BertModel, BertTokenizer

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model_dir = tmp_path / "tiny"
    config = BertConfig(vocab_size=10, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32)
    BertModel(config).save_pretrained(model_dir)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "orion", "launches", "in", "june", "."]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(model_dir)

    library = Library(tmp_path / "data", str(model_dir))
    text = "Orion launches in June."
    library.add([extract("orion.txt", text.encode())])
    question = Question(question=text, hybrid=False, rerank=False)
    assert library.search(text, question)[0]["filename"] == "orion.txt"
