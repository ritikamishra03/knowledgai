"""Run isolated synthetic cases. Only --ragas enables the paid judge."""
import argparse
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from app.answers import ask
from app.extraction import extract
from app.library import Library
from app.main import Question

CASES = [
    ("When does Orion launch?", "orion.txt", "June"),
    ("When does Vega launch?", "vega.txt", "August"),
    ("When are returns due?", "library.txt", "fourteen days"),
    ("When does the library open?", "library.txt", "nine"),
    ("Which month is the liftoff of Vega?", "vega.txt", "August"),
    ("Who designed the spacecraft?", None, None),
]


def judge(samples):
    from openai import OpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import Faithfulness, LLMContextRecall

    llm = llm_factory(os.environ["JUDGE_MODEL"], client=OpenAI())
    print(evaluate(dataset=EvaluationDataset.from_list(samples),
                   metrics=[Faithfulness(), LLMContextRecall()], llm=llm, raise_exceptions=True))


def run(path, paid, hybrid=True, rerank=True):
    library = Library(path, os.getenv("EMBED_MODEL", "hash"))
    library.add([extract(p.name, p.read_bytes()) for p in sorted(Path("examples").glob("*.txt"))])
    samples, times = [], []
    hits = answers = refusals = 0
    for i, (question, filename, expected) in enumerate(CASES):
        request = Question(question=question, session_id=str(i), k=3, hybrid=hybrid, rerank=rerank)
        rows = library.search(question, request)
        response = ask(library, request)
        times.append(response["latency_ms"])
        print(question, response["answer"])
        if not filename:
            refusals += int(not response["citations"])
            continue
        hits += any(r["filename"] == filename for r in rows)
        answers += expected.casefold() in response["answer"].casefold() and any(
            r["filename"] == filename for r in response["citations"])
        samples.append(dict(user_input=question, reference=expected,
                            retrieved_contexts=[r["text"] for r in rows],
                            response=response["answer"]))
    print(f"Hit@3 {hits}/{len(samples)}, cited keyword {answers}/{len(samples)}, "
          f"abstentions {refusals}/{len(CASES)-len(samples)}, median {median(times)} ms")
    if paid:
        judge(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ragas", action="store_true")
    parser.add_argument("--vector-only", action="store_true", help="Disable BM25 fusion")
    parser.add_argument("--no-rerank", action="store_true")
    options = parser.parse_args()
    with TemporaryDirectory() as directory:
        run(directory, options.ragas, not options.vector_only, not options.no_rerank)
