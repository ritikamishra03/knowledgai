"""Optional CPU inference. Only publish a generated span when it exists in the source."""
import re
from functools import lru_cache


@lru_cache(maxsize=1)
def load_model(name):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, use_safetensors=True)
    return tokenizer, model.eval()


def generate_span(name, question, rows):
    tokenizer, model = load_model(name)
    context = "\n".join(r["text"] for r in rows)
    prompt = f"Answer the question using only the context.\nQuestion: {question}\nContext: {context}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    generated = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    answer = tokenizer.decode(generated[0], skip_special_tokens=True).strip().rstrip(".")
    counts = (inputs.input_ids.shape[1], generated.shape[1] - 1)
    if answer:
        for number, row in enumerate(rows, 1):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", row["text"]):
                if re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", sentence, re.I):
                    return [dict(answer=answer, source=number, quote=sentence)], counts
    return [], counts
