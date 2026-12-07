"""Fast hybrid (SigLIP visual + SQLite FTS5 transcript/metadata) search engine."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pillow_heif
from PIL import Image, ImageDraw, ImageOps

from .config import IndexPaths, load_config, load_taxonomy, resolve_binary
from .db import VectorStore, decode_best_tags, get_conn, get_meta_embed_dim, init_db

pillow_heif.register_heif_opener()


def _fts_query(raw: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9]+", raw.lower())
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"*' for t in tokens)


def search_catalog(
    paths: IndexPaths,
    *,
    query: str = "",
    media_type: str = "all",
    tier: str = "all",
    orientation: str = "all",
    collection: str = "",
    project: str = "",
    filters: dict[str, str] | None = None,
    tag: str = "",
    has_speech: bool = False,
    min_duration: float | None = None,
    max_duration: float | None = None,
    mode: str = "hybrid",
    include_dupes: bool = False,
    limit: int = 15,
    device: str = "auto",
    vision: Any | None = None,
) -> list[dict[str, Any]]:
    conn = get_conn(paths.db_path)
    init_db(conn)

    # 1. Structured SQL filter -> eligible media IDs
    where = ["m.status = 'indexed'"]
    params: list[Any] = []

    if not include_dupes:
        where.append("m.duplicate_of IS NULL")
    if media_type != "all":
        where.append("m.media_type = ?")
        params.append(media_type)
    if tier != "all":
        where.append("m.tier = ?")
        params.append(tier)
    if orientation != "all":
        where.append("m.orientation = ?")
        params.append(orientation)
    if collection:
        where.append("LOWER(m.collection) LIKE ?")
        params.append(f"%{collection.lower()}%")
    if project:
        where.append("(LOWER(m.project_id) LIKE ? OR LOWER(m.project_label) LIKE ?)")
        params.extend([f"%{project.lower()}%", f"%{project.lower()}%"])
    if tag:
        where.append("LOWER(m.tags_text) LIKE ?")
        params.append(f"%{tag.lower()}%")
    if has_speech:
        where.append("LENGTH(TRIM(m.transcript)) > 0")
    if min_duration is not None:
        where.append("m.duration_sec >= ?")
        params.append(min_duration)
    if max_duration is not None:
        where.append("m.duration_sec <= ?")
        params.append(max_duration)

    for group, label in (filters or {}).items():
        where.append(
            "EXISTS (SELECT 1 FROM media_tags mt WHERE mt.media_id = m.id AND mt.tag_group = ? AND mt.label = ?)"
        )
        params.extend([group, label])

    sql = f"SELECT m.* FROM media m WHERE {' AND '.join(where)}"
    eligible_rows = conn.execute(sql, params).fetchall()
    if not eligible_rows:
        conn.close()
        return []

    eligible_map = {int(r["id"]): dict(r) for r in eligible_rows}
    eligible_ids = set(eligible_map.keys())

    # No query string -> return filtered items directly (primary tier first)
    if not query.strip():
        ordered = sorted(
            eligible_map.values(),
            key=lambda r: (0 if r["tier"] == "primary" else 1, -(r["duration_sec"] or 0), r["rel_path"]),
        )[:limit]
        conn.close()
        return [_format_result(r, score=1.0) for r in ordered]

    visual_scores: dict[int, float] = {}
    visual_best_ts: dict[int, float | None] = {}
    text_scores: dict[int, float] = {}
    text_snippets: dict[int, list[dict[str, Any]]] = {}

    # 2. Visual semantic search via SigLIP float16 matrix
    if mode in ("hybrid", "visual"):
        dim = get_meta_embed_dim(conn)
        vstore = VectorStore(paths.emb_path, dim=dim)
        mat = vstore.memmap()
        if len(mat) > 0:
            if vision is None:
                cfg = load_config(paths)
                from .vision import VisionEngine

                vision = VisionEngine(
                    cfg["embed_model"],
                    cfg["embed_pretrained"],
                    taxonomy={"groups": {}},
                    device=device,
                )
            q_vec = vision.encode_texts([query])[0].astype(np.float32)

            emb_rows = conn.execute(
                "SELECT vec_row, media_id, timestamp_sec FROM embeddings WHERE active = 1"
            ).fetchall()
            vec_indices = []
            mids = []
            ts_list = []
            for er in emb_rows:
                mid = int(er["media_id"])
                vrow = int(er["vec_row"])
                if mid in eligible_ids and vrow < len(mat):
                    vec_indices.append(vrow)
                    mids.append(mid)
                    ts_list.append(er["timestamp_sec"])

            if vec_indices:
                idx_arr = np.asarray(vec_indices, dtype=np.int64)
                sims = np.empty(len(idx_arr), dtype=np.float32)
                chunk = 8192
                for c0 in range(0, len(idx_arr), chunk):
                    sub = mat[idx_arr[c0 : c0 + chunk]].astype(np.float32)
                    sims[c0 : c0 + chunk] = sub @ q_vec

                for mid, ts, sc in zip(mids, ts_list, sims.tolist()):
                    if mid not in visual_scores or sc > visual_scores[mid]:
                        visual_scores[mid] = sc
                        visual_best_ts[mid] = ts

    # 3. FTS5 text / transcript / path / tag search
    if mode in ("hybrid", "text"):
        ftsq = _fts_query(query)
        if ftsq:
            try:
                rows = conn.execute(
                    "SELECT media_id, bm25(media_fts) AS rank FROM media_fts WHERE media_fts MATCH ? ORDER BY rank LIMIT 200",
                    (ftsq,),
                ).fetchall()
                for rank_idx, r in enumerate(rows):
                    mid = int(r["media_id"])
                    if mid in eligible_ids:
                        text_scores[mid] = 1.0 / (rank_idx + 1)
            except Exception:
                pass

            try:
                seg_rows = conn.execute(
                    "SELECT media_id, start_sec, end_sec, text, bm25(segments_fts) AS rank "
                    "FROM segments_fts WHERE segments_fts MATCH ? ORDER BY rank LIMIT 200",
                    (ftsq,),
                ).fetchall()
                for rank_idx, r in enumerate(seg_rows):
                    mid = int(r["media_id"])
                    if mid in eligible_ids:
                        seg_boost = 1.2 / (rank_idx + 1)
                        text_scores[mid] = max(text_scores.get(mid, 0.0), seg_boost)
                        text_snippets.setdefault(mid, []).append(
                            {
                                "start_sec": r["start_sec"],
                                "end_sec": r["end_sec"],
                                "text": r["text"],
                            }
                        )
            except Exception:
                pass

    # 4. Fuse rankings
    final_scores: dict[int, float] = {}
    if mode == "visual":
        final_scores = visual_scores
    elif mode == "text":
        final_scores = text_scores
    else:
        vis_ranked = sorted(visual_scores.items(), key=lambda kv: kv[1], reverse=True)
        txt_ranked = sorted(text_scores.items(), key=lambda kv: kv[1], reverse=True)
        vis_rank_map = {mid: i for i, (mid, _) in enumerate(vis_ranked)}
        txt_rank_map = {mid: i for i, (mid, _) in enumerate(txt_ranked)}

        cand_ids = set(visual_scores.keys()) | set(text_scores.keys())
        for mid in cand_ids:
            v_sim = visual_scores.get(mid, 0.0)
            v_rrf = 1.0 / (30.0 + vis_rank_map[mid]) if mid in vis_rank_map else 0.0
            t_rrf = 1.35 / (20.0 + txt_rank_map[mid]) if mid in txt_rank_map else 0.0
            final_scores[mid] = round(v_sim * 1.5 + v_rrf * 10.0 + t_rrf * 12.0, 5)

    top_ids = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    results = []
    for mid, sc in top_ids:
        rec = eligible_map[mid]
        snips = text_snippets.get(mid, [])[:3]
        best_ts = visual_best_ts.get(mid)
        if snips and best_ts is None:
            best_ts = snips[0]["start_sec"]
        results.append(
            _format_result(
                rec,
                score=round(sc, 4),
                visual_sim=round(visual_scores.get(mid, 0.0), 4) if mid in visual_scores else None,
                best_timestamp_sec=best_ts,
                matching_segments=snips,
            )
        )

    conn.close()
    return results


def _format_result(
    rec: dict[str, Any],
    *,
    score: float,
    visual_sim: float | None = None,
    best_timestamp_sec: float | None = None,
    matching_segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": rec["id"],
        "score": score,
        "visual_sim": visual_sim,
        "media_type": rec["media_type"],
        "tier": rec["tier"],
        "collection": rec["collection"],
        "rel_path": rec["rel_path"],
        "abs_path": rec["abs_path"],
        "width": rec["width"],
        "height": rec["height"],
        "orientation": rec["orientation"],
        "duration_sec": rec["duration_sec"],
        "categories": decode_best_tags(rec.get("tags_best_json")),
        "tags": rec["tags_text"].split() if rec["tags_text"] else [],
        "project_id": rec["project_id"] or None,
        "project_label": rec["project_label"] or None,
        "captured_at": rec["captured_at"] or None,
        "best_timestamp_sec": best_timestamp_sec,
        "thumb_path": rec["thumb_path"] or None,
    }
    if rec["media_type"] == "video":
        tr = rec["transcript"] or ""
        out["transcript_preview"] = (tr[:180] + "...") if len(tr) > 180 else tr
        if matching_segments:
            out["matching_segments"] = matching_segments
    return out


def find_before_after_projects(
    paths: IndexPaths,
    *,
    group: str = "",
    before_label: str = "",
    after_label: str = "",
    split_label: str = "",
    filters: dict[str, str] | None = None,
    min_photos: int = 4,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Surface project folders with the strongest Before & After image pairs using taxonomy scores."""
    cfg = load_config(paths)
    taxonomy = load_taxonomy(cfg, index_dir=paths.index_dir)
    ba_cfg = taxonomy.get("before_after") or {}

    grp = group or ba_cfg.get("group", "")
    b_lbl = before_label or ba_cfg.get("before_label", "")
    a_lbl = after_label or ba_cfg.get("after_label", "")
    s_lbl = split_label or ba_cfg.get("split_label", "")

    if not (grp and b_lbl and a_lbl):
        raise ValueError(
            "Before/After pairing requires a taxonomy with a 'before_after' config (e.g. `--preset local-services`) "
            "or explicit `--group`, `--before-label`, and `--after-label` arguments."
        )

    conn = get_conn(paths.db_path)
    init_db(conn)
    where = ["m.status = 'indexed'", "m.duplicate_of IS NULL", "m.project_id != ''", "m.media_type = 'image'"]
    params: list[Any] = []
    for fg, fl in (filters or {}).items():
        where.append(
            "EXISTS (SELECT 1 FROM media_tags mt WHERE mt.media_id = m.id AND mt.tag_group = ? AND mt.label = ?)"
        )
        params.extend([fg, fl])

    rows = conn.execute(
        f"SELECT m.id, m.abs_path, m.rel_path, m.project_id, m.project_label, m.tags_best_json, "
        f"m.tags_scores_json, m.captured_at, m.orientation "
        f"FROM media m WHERE {' AND '.join(where)}",
        params,
    ).fetchall()
    conn.close()

    by_project: dict[str, dict[str, Any]] = {}
    for r in rows:
        try:
            scores = json.loads(r["tags_scores_json"] or "{}")
            gscores = scores.get(grp, {})
            before_sc = float(gscores.get(b_lbl, 0.0))
            after_sc = float(gscores.get(a_lbl, 0.0))
            split_sc = float(gscores.get(s_lbl, 0.0)) if s_lbl else 0.0
        except Exception:
            continue

        pid = r["project_id"]
        entry = by_project.setdefault(
            pid,
            {
                "project_id": pid,
                "project_label": r["project_label"],
                "count": 0,
                "best_before": None,
                "best_after": None,
                "best_split": None,
            },
        )
        entry["count"] += 1
        before_margin = before_sc - after_sc * 0.5
        after_margin = after_sc - before_sc * 0.5
        item = {
            "id": r["id"],
            "abs_path": r["abs_path"],
            "orientation": r["orientation"],
            "captured_at": r["captured_at"],
        }

        if entry["best_before"] is None or before_margin > entry["best_before"]["_m"]:
            entry["best_before"] = {**item, "score": round(before_sc, 4), "_m": before_margin}
        if entry["best_after"] is None or after_margin > entry["best_after"]["_m"]:
            entry["best_after"] = {**item, "score": round(after_sc, 4), "_m": after_margin}
        if s_lbl and (entry["best_split"] is None or split_sc > entry["best_split"]["score"]):
            entry["best_split"] = {**item, "score": round(split_sc, 4)}

    ranked = []
    for proj in by_project.values():
        if proj["count"] < min_photos or not proj["best_before"] or not proj["best_after"]:
            continue
        if proj["best_before"]["id"] == proj["best_after"]["id"]:
            continue
        split_bonus = (proj["best_split"]["score"] * 0.5) if proj["best_split"] else 0.0
        pair_score = proj["best_before"]["_m"] + proj["best_after"]["_m"] + split_bonus
        out: dict[str, Any] = {
            "project_id": proj["project_id"],
            "project_label": proj["project_label"],
            "photo_count": proj["count"],
            "pair_score": round(pair_score, 4),
            "best_before": {k: v for k, v in proj["best_before"].items() if k != "_m"},
            "best_after": {k: v for k, v in proj["best_after"].items() if k != "_m"},
        }
        if proj["best_split"]:
            out["best_split"] = proj["best_split"]
        ranked.append(out)

    ranked.sort(key=lambda x: x["pair_score"], reverse=True)
    return ranked[:limit]


def render_search_contact_sheet(results: list[dict[str, Any]], out_path: Path) -> Path:
    """Render a numbered visual contact sheet JPEG of top search hits for rapid inspection."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return out_path

    cols = min(4, len(results))
    rows = (len(results) + cols - 1) // cols
    cell_w, cell_h = 320, 340
    bg = (20, 25, 35)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), bg)
    draw = ImageDraw.Draw(sheet)

    ffmpeg = None
    if any(r["media_type"] == "video" for r in results):
        ffmpeg = resolve_binary("ffmpeg")

    with tempfile.TemporaryDirectory(prefix="lvsi_cs_") as tmpdir:
        for idx, res in enumerate(results):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            im = None
            try:
                if res["media_type"] == "image":
                    with Image.open(res["abs_path"]) as raw:
                        im = ImageOps.exif_transpose(raw).convert("RGB")
                elif ffmpeg:
                    ts = res.get("best_timestamp_sec") or 1.0
                    jpg = Path(tmpdir) / f"v_{idx}.jpg"
                    subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-ss",
                            f"{ts:.2f}",
                            "-i",
                            res["abs_path"],
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale='min(400,iw)':-2",
                            str(jpg),
                        ],
                        check=True,
                        timeout=15,
                    )
                    if jpg.exists():
                        with Image.open(jpg) as raw:
                            im = raw.convert("RGB")
            except Exception:
                im = None

            if im is not None:
                im.thumbnail((cell_w - 12, cell_h - 62), Image.Resampling.BILINEAR)
                px = x0 + (cell_w - im.width) // 2
                py = y0 + 28 + (cell_h - 62 - im.height) // 2
                sheet.paste(im, (px, py))

            kind = "VID" if res["media_type"] == "video" else "IMG"
            ts_str = f" @{int(res['best_timestamp_sec'])}s" if res.get("best_timestamp_sec") is not None else ""
            header = f"#{idx + 1} [{kind} id={res['id']}{ts_str}] {res['score']:.2f}"
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 2, y0 + 24], fill=bg)
            draw.text((x0 + 8, y0 + 6), header, fill=(245, 158, 11))

            fname = Path(res["rel_path"]).name[:34]
            cats = list((res.get("categories") or {}).values())
            meta_line = " | ".join(c[:15] for c in cats[:2]) if cats else res.get("orientation", "")
            draw.text((x0 + 8, y0 + cell_h - 32), fname, fill=(255, 255, 255))
            draw.text((x0 + 8, y0 + cell_h - 17), meta_line, fill=(180, 195, 212))

    sheet.save(out_path, "JPEG", quality=85, optimize=True)
    return out_path
