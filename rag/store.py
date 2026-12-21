"""Single-library SQLite storage. Commit a whole document or none of it."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Passage:
    id: int
    document_id: str
    filename: str
    page: int
    text: str


class Library:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS documents(
                    id TEXT PRIMARY KEY, filename TEXT, pages INTEGER, chunks INTEGER
                );
                CREATE TABLE IF NOT EXISTS passages(
                    id INTEGER PRIMARY KEY, document_id TEXT REFERENCES documents(id)
                    ON DELETE CASCADE, page INTEGER, text TEXT, vector BLOB
                );
                CREATE INDEX IF NOT EXISTS by_document ON passages(document_id);
            """)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def documents(self):
        with closing(self.connect()) as db:
            return [
                dict(r) for r in db.execute("SELECT * FROM documents ORDER BY rowid")
            ]

    def add(self, key, filename, pages, chunks, vectors):
        with closing(self.connect()) as db, db:
            inserted = db.execute(
                "INSERT OR IGNORE INTO documents VALUES(?,?,?,?)",
                (key, filename, pages, len(chunks)),
            ).rowcount
            if inserted:
                db.executemany(
                    "INSERT INTO passages(document_id,page,text,vector) VALUES(?,?,?,?)",
                    (
                        (key, page, text, vector.astype("<f4").tobytes())
                        for (page, text), vector in zip(chunks, vectors, strict=True)
                    ),
                )
            return dict(
                db.execute("SELECT * FROM documents WHERE id=?", (key,)).fetchone()
            )

    def read(self, document_id=None):
        sql = """SELECT p.id, p.document_id, d.filename, p.page, p.text, p.vector
                 FROM passages p JOIN documents d ON p.document_id=d.id"""
        if document_id:
            sql += " WHERE p.document_id=?"
        with closing(self.connect()) as db:
            rows = db.execute(
                sql + " ORDER BY p.id", (document_id,) if document_id else ()
            ).fetchall()
        passages = [Passage(*r[:5]) for r in rows]
        matrix = np.array([np.frombuffer(r[5], dtype="<f4") for r in rows])
        return passages, matrix

    def delete(self, key: str) -> bool:
        with closing(self.connect()) as db, db:
            return bool(db.execute("DELETE FROM documents WHERE id=?", (key,)).rowcount)
