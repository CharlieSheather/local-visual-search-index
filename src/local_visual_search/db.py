"""SQLite + FTS5 metadata store and append-only Float16 vector store."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_EMBED_DIM, IndexPaths


def get_conn(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(
    conn: sqlite3.Connection,
    embed_model: str = "ViT-B-16-SigLIP:webli",
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS media (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT UNIQUE NOT NULL,
            abs_path TEXT NOT NULL,
            media_type TEXT NOT NULL,          -- 'image' | 'video'
            tier TEXT NOT NULL DEFAULT 'primary', -- 'primary' | 'archive'
            collection TEXT NOT NULL DEFAULT '',
            project_id TEXT NOT NULL DEFAULT '',
            project_label TEXT NOT NULL DEFAULT '',
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            duplicate_of INTEGER,              -- media.id of canonical copy if exact duplicate
            width INTEGER,
            height INTEGER,
            orientation TEXT NOT NULL DEFAULT '',
            rotation INTEGER DEFAULT 0,
            duration_sec REAL,
            fps REAL,
            has_audio INTEGER DEFAULT 0,
            captured_at TEXT NOT NULL DEFAULT '',
            thumb_path TEXT NOT NULL DEFAULT '',
            transcript TEXT NOT NULL DEFAULT '',
            tags_best_json TEXT NOT NULL DEFAULT '{}',
            tags_scores_json TEXT NOT NULL DEFAULT '{}',
            tags_text TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'indexed',
            error_msg TEXT NOT NULL DEFAULT '',
            indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_media_type ON media(media_type);
        CREATE INDEX IF NOT EXISTS idx_media_tier ON media(tier);
        CREATE INDEX IF NOT EXISTS idx_media_hash ON media(content_hash);
        CREATE INDEX IF NOT EXISTS idx_media_project ON media(project_id);
        CREATE INDEX IF NOT EXISTS idx_media_collection ON media(collection);
        CREATE INDEX IF NOT EXISTS idx_media_orientation ON media(orientation);

        CREATE TABLE IF NOT EXISTS media_tags (
            media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            tag_group TEXT NOT NULL,
            label TEXT NOT NULL,
            score REAL NOT NULL,
            is_primary INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (media_id, tag_group, label)
        );
        CREATE INDEX IF NOT EXISTS idx_mtags_group_label ON media_tags(tag_group, label);
        CREATE INDEX IF NOT EXISTS idx_mtags_media ON media_tags(media_id);

        CREATE TABLE IF NOT EXISTS video_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_vseg_media ON video_segments(media_id);

        CREATE TABLE IF NOT EXISTS embeddings (
            vec_row INTEGER PRIMARY KEY,       -- 0-based row index in embeddings.f16
            media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            timestamp_sec REAL,                -- NULL for images, seconds for video keyframes
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_emb_media ON embeddings(media_id);
        CREATE INDEX IF NOT EXISTS idx_emb_active ON embeddings(active);

        CREATE VIRTUAL TABLE IF NOT EXISTS media_fts USING fts5(
            media_id UNINDEXED,
            rel_path,
            collection,
            project_id,
            project_label,
            tags_text,
            transcript,
            tokenize='porter unicode61'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
            media_id UNINDEXED,
            start_sec UNINDEXED,
            end_sec UNINDEXED,
            text,
            tokenize='porter unicode61'
        );
        """
    )
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('embed_model', ?)", (embed_model,))
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('embed_dim', ?)", (str(embed_dim),))
    conn.commit()


def get_meta_embed_dim(conn: sqlite3.Connection, default: int = DEFAULT_EMBED_DIM) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key = 'embed_dim'").fetchone()
    if row is not None:
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            pass
    return default


class VectorStore:
    """Append-only raw float16 matrix stored on disk (embeddings.f16)."""

    def __init__(self, path: Path, dim: int = DEFAULT_EMBED_DIM):
        self.path = path
        self.dim = dim
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")

    @property
    def num_rows(self) -> int:
        if not self.path.exists():
            return 0
        return self.path.stat().st_size // (self.dim * 2)

    def append(self, vecs: np.ndarray) -> int:
        """Append (N, D) L2-normalized vectors. Returns starting 0-based row index."""
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {arr.shape[1]}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-8)
        f16 = arr.astype(np.float16)
        start_row = self.num_rows
        with open(self.path, "ab") as f:
            f.write(f16.tobytes())
        return start_row

    def memmap(self) -> np.ndarray:
        n = self.num_rows
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float16)
        return np.memmap(self.path, dtype=np.float16, mode="r", shape=(n, self.dim))


def replace_media_tags(
    conn: sqlite3.Connection,
    media_id: int,
    best: dict[str, str],
    scores: dict[str, dict[str, float]],
) -> None:
    conn.execute("DELETE FROM media_tags WHERE media_id = ?", (media_id,))
    rows: list[tuple[int, str, str, float, int]] = []
    for group, top_label in best.items():
        g_scores = scores.get(group, {})
        top_score = float(g_scores.get(top_label, 0.0))
        rows.append((media_id, group, top_label, top_score, 1))
        for lbl, sc in g_scores.items():
            if lbl != top_label and float(sc) >= top_score - 0.015 and float(sc) >= 0.08:
                rows.append((media_id, group, lbl, float(sc), 0))
    if rows:
        conn.executemany(
            "INSERT OR REPLACE INTO media_tags(media_id, tag_group, label, score, is_primary) VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def upsert_fts_for_media(conn: sqlite3.Connection, media_id: int) -> None:
    row = conn.execute(
        "SELECT id, rel_path, collection, project_id, project_label, tags_text, transcript FROM media WHERE id = ?",
        (media_id,),
    ).fetchone()
    conn.execute("DELETE FROM media_fts WHERE media_id = ?", (media_id,))
    if row is not None:
        conn.execute(
            "INSERT INTO media_fts(media_id, rel_path, collection, project_id, project_label, tags_text, transcript) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["id"],
                row["rel_path"],
                row["collection"],
                row["project_id"],
                row["project_label"],
                row["tags_text"],
                row["transcript"],
            ),
        )


def replace_video_segments(
    conn: sqlite3.Connection, media_id: int, segments: list[tuple[float, float, str]]
) -> None:
    conn.execute("DELETE FROM video_segments WHERE media_id = ?", (media_id,))
    conn.execute("DELETE FROM segments_fts WHERE media_id = ?", (media_id,))
    if segments:
        conn.executemany(
            "INSERT INTO video_segments(media_id, start_sec, end_sec, text) VALUES (?, ?, ?, ?)",
            [(media_id, s, e, t) for s, e, t in segments],
        )
        conn.executemany(
            "INSERT INTO segments_fts(media_id, start_sec, end_sec, text) VALUES (?, ?, ?, ?)",
            [(media_id, s, e, t) for s, e, t in segments],
        )


def delete_media_by_id(conn: sqlite3.Connection, media_id: int, thumbs_dir: Path | None = None) -> None:
    row = conn.execute("SELECT thumb_path FROM media WHERE id = ?", (media_id,)).fetchone()
    conn.execute("UPDATE embeddings SET active = 0 WHERE media_id = ?", (media_id,))
    conn.execute("DELETE FROM media_tags WHERE media_id = ?", (media_id,))
    conn.execute("DELETE FROM media_fts WHERE media_id = ?", (media_id,))
    conn.execute("DELETE FROM segments_fts WHERE media_id = ?", (media_id,))
    conn.execute("DELETE FROM media WHERE id = ?", (media_id,))
    if row and row["thumb_path"]:
        tp = Path(row["thumb_path"])
        if tp.exists() and (thumbs_dir is None or str(tp.resolve()).startswith(str(thumbs_dir.resolve()))):
            try:
                tp.unlink()
            except OSError:
                pass


def compact_store(paths: IndexPaths) -> dict[str, Any]:
    """Reclaim disk space from inactive embeddings and vacuum SQLite."""
    conn = get_conn(paths.db_path)
    init_db(conn)
    dim = get_meta_embed_dim(conn)
    vstore = VectorStore(paths.emb_path, dim=dim)
    active_rows = conn.execute(
        "SELECT vec_row, media_id, timestamp_sec FROM embeddings WHERE active = 1 ORDER BY vec_row"
    ).fetchall()
    before_rows = vstore.num_rows
    if len(active_rows) == before_rows:
        conn.close()
        return {"compacted": False, "before_rows": before_rows, "after_rows": len(active_rows)}

    mat = vstore.memmap()
    tmp_emb = paths.emb_path.with_suffix(".f16.tmp")
    if tmp_emb.exists():
        tmp_emb.unlink()
    new_vstore = VectorStore(tmp_emb, dim=dim)
    idx_arr = np.asarray([r["vec_row"] for r in active_rows], dtype=np.int64)
    chunk = 8192
    for c0 in range(0, len(idx_arr), chunk):
        vecs = mat[idx_arr[c0 : c0 + chunk]].astype(np.float32)
        new_vstore.append(vecs)

    conn.execute("DELETE FROM embeddings")
    conn.executemany(
        "INSERT INTO embeddings(vec_row, media_id, timestamp_sec, active) VALUES (?, ?, ?, 1)",
        [(i, r["media_id"], r["timestamp_sec"]) for i, r in enumerate(active_rows)],
    )
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    tmp_emb.replace(paths.emb_path)
    return {"compacted": True, "before_rows": before_rows, "after_rows": len(active_rows)}


def decode_best_tags(raw: str | None) -> dict[str, str]:
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}
