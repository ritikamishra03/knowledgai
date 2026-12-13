import hashlib
import json
import sqlite3
from pathlib import Path
from threading import RLock

from app.dialogue import correct
from app.retrieval import Encoder, chunks, retrieve


class Library:
    """SQLite owns the records. Chroma is a rebuildable index."""

    def __init__(self, path, model):
        import chromadb
        from chromadb.config import Settings

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.db = sqlite3.connect(path / "library.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS chunks(
                id TEXT PRIMARY KEY, document_id TEXT, filename TEXT, page INTEGER, text TEXT);
            CREATE TABLE IF NOT EXISTS turns(
                session TEXT, question TEXT, response TEXT);
            CREATE INDEX IF NOT EXISTS by_session ON turns(session);
        """)
        self.encoder = Encoder(model)
        client = chromadb.PersistentClient(path=str(path / "vectors"),
                                         settings=Settings(anonymized_telemetry=False))
        name = "chunks_" + hashlib.sha256(("hash-v2" if model == "hash" else model).encode()).hexdigest()[:16]
        self.index = client.get_or_create_collection(
            name, embedding_function=None, metadata={"hnsw:space": "cosine"})
        existing = set(self.index.get(include=[])["ids"])
        rows = self.rows()
        stale = existing.difference(row["id"] for row in rows)
        if stale:
            self.index.delete(ids=sorted(stale))
        self._index([r for r in rows if r["id"] not in existing])

    def rows(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM chunks ORDER BY rowid")]

    def _index(self, rows):
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            self.index.upsert(ids=[r["id"] for r in batch],
                              embeddings=self.encoder.encode([r["text"] for r in batch]))

    def add(self, documents):
        with self.lock, self.db:
            new = {}
            for doc in documents:
                key = hashlib.sha256(doc.model_dump_json().encode()).hexdigest()
                if self.db.execute("SELECT 1 FROM chunks WHERE document_id=?", (key,)).fetchone():
                    continue
                for i, (page, text) in enumerate(chunks(doc)):
                    uid = f"{key}-{i}"
                    new[uid] = dict(id=uid, document_id=key, filename=doc.filename,
                                    page=page, text=text)
            self._index(list(new.values()))
            self.db.executemany(
                "INSERT INTO chunks VALUES (:id,:document_id,:filename,:page,:text)", new.values())
            return {"added_chunks": len(new), "documents": self.documents()}

    def documents(self):
        with self.lock:
            return [dict(r) for r in self.db.execute("""
                SELECT document_id, filename, count(*) AS chunks
                FROM chunks GROUP BY document_id ORDER BY filename""")]

    def delete(self, document_id):
        """Purge the active vectors and any stored turns quoting the document."""
        with self.lock, self.db:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM chunks WHERE document_id=?", (document_id,))]
            if not ids:
                return None
            self.index.delete(ids=ids)
            self.db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            count = self.db.execute("""
                DELETE FROM turns WHERE EXISTS (
                    SELECT 1 FROM json_each(turns.response, '$.citations')
                    WHERE json_extract(value, '$.document_id') = ?
                )""", (document_id,)).rowcount
            return {"deleted_chunks": len(ids), "deleted_turns": count}

    def correct_question(self, question):
        with self.lock:
            return correct(question, self.rows())

    def search(self, query, options):
        with self.lock:
            return retrieve(self.index, self.encoder, self.rows(), query, options.k,
                            options.hybrid, options.rerank)

    def history(self, session):
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM turns WHERE session=? ORDER BY rowid DESC LIMIT 20", (session,))
            return [{"question": r["question"], **json.loads(r["response"])} for r in rows][::-1]

    def save(self, session, question, response):
        with self.lock, self.db:
            # A document may have been removed during a hosted model call.
            for source in response["citations"]:
                if not self.db.execute("SELECT 1 FROM chunks WHERE id=?", (source["id"],)).fetchone():
                    return False
            self.db.execute("INSERT INTO turns VALUES (?,?,?)",
                            (session, question, json.dumps(response)))
            return True
