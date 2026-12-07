"""CLI for Local Visual Search Index (lvsi) — human and AI-agent friendly."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import (
    IndexPaths,
    default_config,
    list_presets,
    load_config,
    load_taxonomy,
    resolve_index_dir,
    save_config,
)
from .db import compact_store, decode_best_tags, get_conn, init_db
from .indexer import retag_catalog, sync_catalog
from .search import find_before_after_projects, render_search_contact_sheet, search_catalog


def _parse_kv_filters(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --filter '{item}'. Expected format: group=label")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _paths_from_args(args: argparse.Namespace, *, for_init: bool = False) -> IndexPaths:
    return IndexPaths.from_dir(resolve_index_dir(args.index_dir, for_init=for_init))


def cmd_init(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args, for_init=True)
    roots = [Path(r).expanduser().resolve() for r in args.roots]
    if not roots:
        roots = [Path.cwd().resolve()]

    cfg = default_config(
        roots=roots,
        preset=args.preset,
        taxonomy_file=str(Path(args.taxonomy).expanduser().resolve()) if args.taxonomy else "",
    )
    if args.whisper_backend:
        cfg["whisper_backend"] = args.whisper_backend
    if args.whisper_model:
        cfg["whisper_model"] = args.whisper_model
    if args.language is not None:
        cfg["whisper_language"] = args.language or None

    # Validate taxonomy immediately
    tax = load_taxonomy(cfg, index_dir=paths.index_dir)
    save_config(paths, cfg)
    conn = get_conn(paths.db_path)
    init_db(conn, embed_model=f"{cfg['embed_model']}:{cfg['embed_pretrained']}", embed_dim=int(cfg["embed_dim"]))
    conn.close()

    payload = {
        "index_dir": str(paths.index_dir),
        "config_path": str(paths.config_path),
        "roots": cfg["roots"],
        "taxonomy": tax.get("name", "custom"),
        "tag_groups": list((tax.get("groups") or {}).keys()),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Initialized index at {paths.index_dir}")
        print(f"  roots:    {', '.join(cfg['roots'])}")
        print(f"  taxonomy: {payload['taxonomy']} (groups: {', '.join(payload['tag_groups']) or 'none'})")
        print("Next step: run `lvsi sync` to index your media.")


def cmd_sync(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    roots = [Path(r).expanduser().resolve() for r in args.root] if args.root else None
    if roots and args.save_root:
        cfg = load_config(paths)
        existing = set(cfg.get("roots", []))
        for r in roots:
            existing.add(str(r))
        cfg["roots"] = sorted(existing)
        save_config(paths, cfg)

    summary = sync_catalog(
        paths,
        roots=roots,
        tier_filter=args.tier,
        batch_size=args.batch_size,
        skip_transcribe=args.skip_transcribe,
        device=args.device,
        verbose=not args.json,
    )
    if args.json:
        print(json.dumps(summary, indent=2))


def cmd_retag(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    cfg = load_config(paths)
    changed = False
    if args.preset:
        cfg["taxonomy_preset"] = args.preset
        cfg["taxonomy_file"] = ""
        changed = True
    if args.taxonomy:
        cfg["taxonomy_file"] = str(Path(args.taxonomy).expanduser().resolve())
        changed = True
    if changed:
        load_taxonomy(cfg, index_dir=paths.index_dir)  # validate before saving
        save_config(paths, cfg)

    summary = retag_catalog(paths, device=args.device, verbose=not args.json)
    if args.json:
        print(json.dumps(summary, indent=2))


def cmd_search(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    filters = _parse_kv_filters(args.filter)
    results = search_catalog(
        paths,
        query=args.query or "",
        media_type=args.type,
        tier=args.tier,
        orientation=args.orientation,
        collection=args.collection,
        project=args.project,
        filters=filters,
        tag=args.tag,
        has_speech=args.has_speech,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        mode=args.mode,
        include_dupes=args.include_dupes,
        limit=args.limit,
        device=args.device,
    )

    if args.contact_sheet and results:
        render_search_contact_sheet(results, Path(args.contact_sheet))

    if args.json:
        print(json.dumps({"query": args.query, "count": len(results), "results": results}, indent=2))
        return

    if not results:
        print("No matching media found.")
        return

    for idx, r in enumerate(results, 1):
        kind = "VID" if r["media_type"] == "video" else "IMG"
        dims = f"{r['width']}x{r['height']}" if r["width"] else "?"
        dur = f" {r['duration_sec']}s" if r["duration_sec"] else ""
        ts = f" @ {r['best_timestamp_sec']:.1f}s" if r.get("best_timestamp_sec") is not None else ""
        print(f"{idx:2d}. [{kind} id={r['id']}] score={r['score']:.3f} ({dims} {r['orientation']}{dur}{ts})")
        print(f"    path: {r['abs_path']}")
        cats = " | ".join(f"{k}={v}" for k, v in (r.get("categories") or {}).items())
        print(f"    meta: tier={r['tier']} | col={r['collection']}" + (f" | {cats}" if cats else ""))
        if r.get("project_id"):
            lbl = f" ({r['project_label']})" if r.get("project_label") and r["project_label"] != r["project_id"] else ""
            print(f"    proj: {r['project_id']}{lbl}")
        if r.get("matching_segments"):
            seg = r["matching_segments"][0]
            print(f"    hit:  [{seg['start_sec']:.1f}s-{seg['end_sec']:.1f}s] \"{seg['text']}\"")
        elif r.get("transcript_preview"):
            print(f"    say:  \"{r['transcript_preview']}\"")

    if args.contact_sheet:
        print(f"\nContact sheet saved to: {args.contact_sheet}")


def cmd_before_after(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    filters = _parse_kv_filters(args.filter)
    projects = find_before_after_projects(
        paths,
        group=args.group,
        before_label=args.before_label,
        after_label=args.after_label,
        split_label=args.split_label,
        filters=filters,
        min_photos=args.min_photos,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps({"count": len(projects), "projects": projects}, indent=2))
        return
    if not projects:
        print("No matching before/after project folders found.")
        return
    for idx, proj in enumerate(projects, 1):
        lbl = f" — {proj['project_label']}" if proj["project_label"] and proj["project_label"] != proj["project_id"] else ""
        print(f"{idx:2d}. {proj['project_id']}{lbl} | photos={proj['photo_count']} | pair_score={proj['pair_score']:.3f}")
        print(f"    BEFORE (id={proj['best_before']['id']}): {proj['best_before']['abs_path']}")
        print(f"    AFTER  (id={proj['best_after']['id']}): {proj['best_after']['abs_path']}")
        if proj.get("best_split"):
            print(f"    SPLIT  (id={proj['best_split']['id']}): {proj['best_split']['abs_path']}")


def cmd_info(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    conn = get_conn(paths.db_path)
    init_db(conn)
    if args.target.isdigit():
        row = conn.execute("SELECT * FROM media WHERE id = ?", (int(args.target),)).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM media WHERE abs_path = ? OR rel_path = ? OR rel_path LIKE ? LIMIT 1",
            (args.target, args.target, f"%{args.target}%"),
        ).fetchone()
    if not row:
        conn.close()
        print(f"Not found: {args.target}", file=sys.stderr)
        sys.exit(1)

    segs = conn.execute(
        "SELECT start_sec, end_sec, text FROM video_segments WHERE media_id = ? ORDER BY start_sec",
        (row["id"],),
    ).fetchall()
    kfs = conn.execute(
        "SELECT timestamp_sec FROM embeddings WHERE media_id = ? AND active = 1 ORDER BY timestamp_sec",
        (row["id"],),
    ).fetchall()
    conn.close()

    data = dict(row)
    data["categories"] = decode_best_tags(data.pop("tags_best_json", "{}"))
    data["scores"] = json.loads(data.pop("tags_scores_json", "{}") or "{}")
    data["segments"] = [dict(s) for s in segs]
    data["keyframe_timestamps"] = [k["timestamp_sec"] for k in kfs if k["timestamp_sec"] is not None]
    print(json.dumps(data, indent=2))


def cmd_stats(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    cfg = load_config(paths)
    conn = get_conn(paths.db_path)
    init_db(conn)

    tag_breakdown: dict[str, list[dict[str, object]]] = {}
    for r in conn.execute(
        """
        SELECT mt.tag_group, mt.label, COUNT(*) AS count
        FROM media_tags mt
        JOIN media m ON m.id = mt.media_id
        WHERE m.status = 'indexed' AND m.duplicate_of IS NULL AND mt.is_primary = 1
        GROUP BY mt.tag_group, mt.label
        ORDER BY mt.tag_group, count DESC
        """
    ).fetchall():
        tag_breakdown.setdefault(r["tag_group"], []).append({"label": r["label"], "count": r["count"]})

    summary = {
        "index_dir": str(paths.index_dir),
        "roots": cfg.get("roots", []),
        "taxonomy_preset": cfg.get("taxonomy_preset"),
        "taxonomy_file": cfg.get("taxonomy_file") or None,
        "db_size_mb": round(paths.db_path.stat().st_size / 1024 / 1024, 2) if paths.db_path.exists() else 0,
        "embeddings_size_mb": round(paths.emb_path.stat().st_size / 1024 / 1024, 2) if paths.emb_path.exists() else 0,
        "total_media": conn.execute("SELECT COUNT(*) FROM media WHERE status='indexed'").fetchone()[0],
        "unique_media": conn.execute(
            "SELECT COUNT(*) FROM media WHERE status='indexed' AND duplicate_of IS NULL"
        ).fetchone()[0],
        "duplicates": conn.execute("SELECT COUNT(*) FROM media WHERE duplicate_of IS NOT NULL").fetchone()[0],
        "errors": conn.execute("SELECT COUNT(*) FROM media WHERE status='error'").fetchone()[0],
        "by_tier_type": [
            dict(r)
            for r in conn.execute(
                "SELECT tier, media_type, COUNT(*) AS count, "
                "SUM(CASE WHEN duplicate_of IS NULL THEN 1 ELSE 0 END) AS unique_count "
                "FROM media WHERE status='indexed' GROUP BY tier, media_type ORDER BY tier, media_type"
            ).fetchall()
        ],
        "videos_with_speech": conn.execute(
            "SELECT COUNT(*) FROM media WHERE media_type='video' AND duplicate_of IS NULL AND LENGTH(TRIM(transcript)) > 0"
        ).fetchone()[0],
        "active_embeddings": conn.execute("SELECT COUNT(*) FROM embeddings WHERE active = 1").fetchone()[0],
        "inactive_embeddings": conn.execute("SELECT COUNT(*) FROM embeddings WHERE active = 0").fetchone()[0],
        "tags_by_group": tag_breakdown,
    }
    conn.close()
    print(json.dumps(summary, indent=2))


def cmd_compact(args: argparse.Namespace) -> None:
    paths = _paths_from_args(args)
    res = compact_store(paths)
    if args.json:
        print(json.dumps(res, indent=2))
    elif not res["compacted"]:
        print("Embeddings store is already compact.")
    else:
        print(f"Compacted embeddings from {res['before_rows']} to {res['after_rows']} active vectors.")


def cmd_presets(args: argparse.Namespace) -> None:
    presets = list_presets()
    if args.json:
        print(json.dumps(presets, indent=2))
        return
    for p in presets:
        print(f"{p['name']}: {p.get('description', '')}")
        for grp, labels in (p.get("groups") or {}).items():
            print(f"  - {grp}: {', '.join(labels.keys())}")
        if p.get("before_after"):
            ba = p["before_after"]
            print(f"  * before/after: {ba['group']} ({ba['before_label']} -> {ba['after_label']})")
    print("none: Disable zero-shot tagging (visual SigLIP + Whisper transcript search only).")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lvsi",
        description="100% Local AI Visual & Spoken-Transcript Search Index for Photos & Videos.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--index-dir",
        default=None,
        help="Path to index directory (default: nearest .lvsi/ or LVSI_INDEX_DIR env var)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # init
    pinit = sub.add_parser("init", help="Initialize a new .lvsi index directory and config.json")
    pinit.add_argument("roots", nargs="*", help="Media folder(s) to index (defaults to current directory)")
    pinit.add_argument("--preset", default="general", help="Built-in taxonomy preset (default: general)")
    pinit.add_argument("--taxonomy", default="", help="Path to a custom taxonomy JSON file")
    pinit.add_argument("--whisper-backend", choices=["auto", "mlx", "faster-whisper", "none"], default=None)
    pinit.add_argument("--whisper-model", default=None, help="Whisper model ID/path")
    pinit.add_argument("--language", default=None, help="Whisper language code (e.g. en, or '' for auto-detect)")
    pinit.add_argument("--json", action="store_true")
    pinit.set_defaults(func=cmd_init)

    # sync
    ps = sub.add_parser("sync", help="Incrementally index new/modified media & remove deleted items")
    ps.add_argument("--tier", choices=["all", "primary", "archive"], default="all")
    ps.add_argument("--root", action="append", help="Extra or custom media root directory")
    ps.add_argument("--save-root", action="store_true", help="Persist --root values into config.json")
    ps.add_argument("--batch-size", type=int, default=64)
    ps.add_argument("--skip-transcribe", action="store_true", help="Skip Whisper audio transcription")
    ps.add_argument("--device", default="auto", help="Torch device: auto | mps | cuda | cpu")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_sync)

    # retag
    pr = sub.add_parser("retag", help="Re-run zero-shot auto-tagging from stored embeddings (fast)")
    pr.add_argument("--preset", default="", help="Switch to a built-in taxonomy preset")
    pr.add_argument("--taxonomy", default="", help="Switch to a custom taxonomy JSON file")
    pr.add_argument("--device", default="auto", help="Torch device: auto | mps | cuda | cpu")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_retag)

    # search
    pq = sub.add_parser("search", help="Hybrid semantic visual + transcript/metadata search")
    pq.add_argument("query", nargs="?", default="", help="Natural language visual or spoken query")
    pq.add_argument("--type", choices=["all", "image", "video"], default="all")
    pq.add_argument("--tier", choices=["all", "primary", "archive"], default="all")
    pq.add_argument("--orientation", choices=["all", "vertical", "horizontal", "square"], default="all")
    pq.add_argument("--collection", default="", help="Substring match on collection/folder name")
    pq.add_argument("--project", default="", help="Substring match on project ID or label")
    pq.add_argument(
        "-f", "--filter", action="append", help="Structured taxonomy filter as group=label (repeatable)"
    )
    pq.add_argument("--tag", default="", help="Substring match on flattened tags")
    pq.add_argument("--has-speech", action="store_true", help="Only return videos with spoken transcripts")
    pq.add_argument("--min-duration", type=float, default=None)
    pq.add_argument("--max-duration", type=float, default=None)
    pq.add_argument("--mode", choices=["hybrid", "visual", "text"], default="hybrid")
    pq.add_argument("--include-dupes", action="store_true")
    pq.add_argument("--limit", type=int, default=15)
    pq.add_argument("--contact-sheet", default="", help="Save numbered visual preview grid JPG to path")
    pq.add_argument("--device", default="auto", help="Torch device: auto | mps | cuda | cpu")
    pq.add_argument("--json", action="store_true")
    pq.set_defaults(func=cmd_search)

    # before-after
    pba = sub.add_parser("before-after", help="Find strongest Before & After pairs across project folders")
    pba.add_argument("--group", default="", help="Override taxonomy group name (e.g. condition)")
    pba.add_argument("--before-label", default="", help="Override 'before' label name")
    pba.add_argument("--after-label", default="", help="Override 'after' label name")
    pba.add_argument("--split-label", default="", help="Optional 'half-done split' label name")
    pba.add_argument("-f", "--filter", action="append", help="Extra group=label filter (repeatable)")
    pba.add_argument("--min-photos", type=int, default=4, help="Minimum images per project folder")
    pba.add_argument("--limit", type=int, default=15)
    pba.add_argument("--json", action="store_true")
    pba.set_defaults(func=cmd_before_after)

    # info
    pi = sub.add_parser("info", help="Full metadata, tag scores, and timestamped transcript for one asset")
    pi.add_argument("target", help="Media ID or file path / substring")
    pi.set_defaults(func=cmd_info)

    # stats
    pst = sub.add_parser("stats", help="Show index statistics and tag distribution")
    pst.set_defaults(func=cmd_stats)

    # compact
    pc = sub.add_parser("compact", help="Compact embeddings.f16 and VACUUM SQLite after deletions")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(func=cmd_compact)

    # presets
    ppr = sub.add_parser("presets", help="List built-in zero-shot taxonomy presets and labels")
    ppr.add_argument("--json", action="store_true")
    ppr.set_defaults(func=cmd_presets)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
