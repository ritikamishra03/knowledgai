"""Retrieval for a small, single-user document collection."""
import hashlib
import math
import re
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter

STOP = set("a an are as at be by can did do does for from how i in is it its of on or that the their they this to was what when where which who why will with and about tell me".split())


def terms(text):
    def normalize(word):
        if len(word) > 5 and word.endswith("ed"):
            return word[:-1]
        if word.endswith(("ches", "shes", "sses", "xes")):
            return word[:-2]
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word

    return [normalize(t) for t in re.findall(r"\w+", text.casefold()) if t not in STOP]


def chunks(document):
    splitter = RecursiveCharacterTextSplitter(chunk_size=650, chunk_overlap=100)
    for passage in document.passages:
        for text in splitter.split_text(passage.text):
            yield passage.page, text


def rewrite(question, previous):
    if previous and re.search(r"\b(it|its|they|their|that|those)\b|^and\b|^what about", question, re.I):
        return f"{question} {previous}"
    return question


class Encoder:
    def __init__(self, name):
        self.name = name
        self.model = None

    def encode(self, texts):
        if self.name != "hash":
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.name, device="cpu")
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        # Offline baseline. Stable feature hashing captures word overlap only.
        vectors = []
        for text in texts:
            vector = [0.0] * 1024
            for token, count in Counter(terms(text)).items():
                key = int(hashlib.sha256(token.encode()).hexdigest(), 16)
                vector[key % len(vector)] += count
            norm = math.sqrt(sum(v*v for v in vector)) or 1
            vectors.append([v / norm for v in vector])
        return vectors


def retrieve(collection, encoder, rows, query, k, hybrid, rerank):
    if not rows or not terms(query):
        return []
    lookup = {row["id"]: row for row in rows}
    size = min(len(rows), max(12, k * 3))
    result = collection.query(query_embeddings=encoder.encode([query]), n_results=size)
    scores = Counter()
    for rank, (key, distance) in enumerate(zip(result["ids"][0], result["distances"][0])):
        if key in lookup and distance < (0.9999 if encoder.name == "hash" else 0.70):
            scores[key] += 1 / (60 + rank)
    words = set(terms(query))
    if hybrid:
        corpus = [terms(row["text"]) or [""] for row in rows]
        bm = bm25(corpus, words)
        matches = [i for i, tokens in enumerate(corpus) if words.intersection(tokens)]
        for rank, i in enumerate(sorted(matches, key=lambda i: -bm[i])[:size]):
            scores[rows[i]["id"]] += 1 / (60 + rank)
    candidates = [lookup[key] for key, _ in scores.most_common(size)]
    if rerank:
        # Break sentence-coverage ties using the whole passage. This helps
        # when an entity and its attributes appear in different sentences.
        frequency = Counter(word for r in candidates for word in set(terms(r["text"])))
        weights = {w: 1 + math.log((1 + len(candidates)) / (1 + frequency[w])) for w in words}

        def coverage(row):
            def score(text):
                return sum(weights[w] for w in sorted(words.intersection(terms(text))))
            strongest = max(score(s) for s in re.split(r"[.!?\n]", row["text"]))
            return strongest + 0.5 * score(row["text"])
        candidates.sort(key=coverage, reverse=True)
    if encoder.name == "hash":
        candidates = [r for r in candidates if words.intersection(terms(r["text"]))]
    return candidates[:k]


def bm25(corpus, words):
    counts = [Counter(tokens) for tokens in corpus]
    n = len(counts)
    average = sum(map(len, corpus)) / n
    scores = [0.0] * n
    for word in words:
        df = sum(word in doc for doc in counts)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, doc in enumerate(counts):
            tf = doc[word]
            scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(corpus[i]) / average))
    return scores
