"""Incremental, resumable local indexer for images and videos."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    DEFAULT_ARCHIVE_FOLDERS,
    DEFAULT_PROJECT_DIR_REGEX,
    DEFAULT_WHISPER_MODEL_FASTER,
    DEFAULT_WHISPER_MODEL_MLX,
    IndexPaths,
    load_config,
    load_taxonomy,
    resolve_binary,
)
from .db import (
    VectorStore,
    delete_media_by_id,
    get_conn,
    get_meta_embed_dim,
    init_db,
    replace_media_tags,
    replace_video_segments,
    upsert_fts_for_media,
)
from .vision import VisionEngine, load_image_rgb

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".avif", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

DATE_IN_NAME_RE = re.compile(r"(20[0-3]\d)[-_]?([01]\d)[-_]?([0-3]\d)")

_FASTER_WHISPER_CACHE: dict[str, Any] = {}


def fast_content_hash(path: Path, size: int) -> str:
    """Fast fingerprint: full blake2b for <=2MB, else size + head/mid/tail 64KB chunks."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        if size <= 2 * 1024 * 1024:
            h.update(f.read())
        else:
            h.update(f.read(65536))
            f.seek(size // 2)
            h.update(f.read(65536))
            f.seek(max(0, size - 65536))
            h.update(f.read(65536))
    return h.hexdigest()


def classify_path(
    rel_path: str,
    archive_folders: list[str] | None = None,
    project_regex: re.Pattern[str] | None = None,
) -> tuple[str, str, str, str]:
    """Return (tier, collection, project_id, project_label) from a relative path."""
    parts = Path(rel_path).parts
    archive_set = {f.strip().lower() for f in (archive_folders or DEFAULT_ARCHIVE_FOLDERS) if f.strip()}
    proj_re = project_regex or re.compile(DEFAULT_PROJECT_DIR_REGEX, re.IGNORECASE)

    tier = "primary"
    collection = parts[0] if len(parts) > 1 else "Root"
    project_id = ""
    project_label = ""

    for idx, part in enumerate(parts[:-1]):
        if part.lower() in archive_set:
            tier = "archive"
            collection = part
            if idx + 1 < len(parts) - 1:
                sub = parts[idx + 1]
                m = proj_re.match(sub)
                if m:
                    project_id = m.group(1).strip()
                    project_label = (m.group(2) if m.lastindex and m.lastindex >= 2 else "").strip().replace("_", " ")
                else:
                    project_id = sub[:60]
                    project_label = sub.replace("_", " ")
            break

    # Also detect project folders directly under root if they match project_regex
    if not project_id and len(parts) >= 2:
        for folder in parts[:-1]:
            m = proj_re.match(folder)
            if m:
                project_id = m.group(1).strip()
                project_label = (m.group(2) if m.lastindex and m.lastindex >= 2 else "").strip().replace("_", " ")
                break

    return tier, collection, project_id, project_label


def orientation_from_wh(w: int | None, h: int | None) -> str:
    if not w or not h:
        return ""
    ratio = w / h
    if ratio < 0.88:
        return "vertical"
    if ratio > 1.14:
        return "horizontal"
    return "square"


def infer_date_from_name(name: str) -> str:
    m = DATE_IN_NAME_RE.search(name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return ""


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.check_output(cmd, timeout=30)
    data = json.loads(out)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    creation_time = (fmt.get("tags") or {}).get("creation_time", "")

    w = h = rotation = 0
    fps = 0.0
    has_audio = 0
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and w == 0:
            w = int(s.get("width") or 0)
            h = int(s.get("height") or 0)
            fr = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
            try:
                num, den = fr.split("/")
                fps = round(float(num) / float(den), 2) if float(den) else 0.0
            except Exception:
                fps = 0.0
            for sd in s.get("side_data_list") or []:
                if "rotation" in sd:
                    rotation = int(sd["rotation"])
            if not rotation and (s.get("tags") or {}).get("rotate"):
                rotation = int(s["tags"]["rotate"])
        elif s.get("codec_type") == "audio":
            has_audio = 1

    disp_w, disp_h = (h, w) if abs(rotation) in (90, 270) else (w, h)
    return {
        "width": disp_w,
        "height": disp_h,
        "rotation": rotation,
        "duration_sec": round(duration, 2),
        "fps": fps,
        "has_audio": has_audio,
        "captured_at": creation_time[:19].replace("T", " ") if creation_time else "",
    }


def extract_video_keyframes(
    path: Path, duration: float, max_frames: int = 16
) -> list[tuple[float, Image.Image]]:
    """Extract evenly spaced keyframes across a video using ffmpeg."""
    ffmpeg = resolve_binary("ffmpeg")
    if duration <= 0.1:
        timestamps = [0.0]
    else:
        n_frames = min(max_frames, max(3, int(round(duration / 3.0)) + 1))
        if duration < 4.0:
            n_frames = 3
        step = duration / (n_frames + 1)
        timestamps = [round(step * (i + 1), 2) for i in range(n_frames)]

    frames: list[tuple[float, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="lvsi_kf_") as tmpdir:
        for idx, ts in enumerate(timestamps):
            out_jpg = Path(tmpdir) / f"f_{idx:02d}.jpg"
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(480,iw)':-2",
                "-q:v",
                "4",
                str(out_jpg),
            ]
            try:
                subprocess.run(cmd, check=True, timeout=20)
                if out_jpg.exists():
                    with Image.open(out_jpg) as im:
                        frames.append((ts, im.convert("RGB")))
            except Exception:
                continue
    return frames


def save_contact_sheet(frames: list[tuple[float, Image.Image]], out_path: Path) -> None:
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    cell_w, cell_h = 260, 260
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 25, 35))
    draw = ImageDraw.Draw(sheet)

    for idx, (ts, im) in enumerate(frames):
        r, c = divmod(idx, cols)
        copy = im.copy()
        copy.thumbnail((cell_w - 8, cell_h - 28), Image.Resampling.BILINEAR)
        x = c * cell_w + (cell_w - copy.width) // 2
        y = r * cell_h + 24 + (cell_h - 28 - copy.height) // 2
        sheet.paste(copy, (x, y))
        mins, secs = divmod(int(ts), 60)
        draw.rectangle([c * cell_w + 4, r * cell_h + 2, c * cell_w + 76, r * cell_h + 20], fill=(20, 25, 35))
        draw.text((c * cell_w + 8, r * cell_h + 4), f"{mins:02d}:{secs:02d}", fill=(245, 158, 11))

    sheet.save(out_path, "JPEG", quality=82, optimize=True)


def _is_hallucinated_text(text: str) -> bool:
    """Detect repetitive Whisper hallucinations on loud wind/machinery noise."""
    t = text.strip()
    if not t or len(t) < 2:
        return True
    words = re.findall(r"[a-zA-Z0-9']+", t.lower())
    if not words:
        return True
    if len(words) >= 6:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.38:
            return True
    return False


def detect_whisper_backend(configured: str = "auto") -> str:
    """Resolve available local transcription backend: 'mlx', 'faster-whisper', or 'none'."""
    if configured == "none":
        return "none"
    if configured in ("auto", "mlx"):
        try:
            import mlx_whisper  # noqa: F401
            return "mlx"
        except ImportError:
            if configured == "mlx":
                raise RuntimeError("whisper_backend='mlx' requested, but mlx-whisper is not installed (`pip install '.[mlx]'`).")
    if configured in ("auto", "faster-whisper"):
        try:
            import faster_whisper  # noqa: F401
            return "faster-whisper"
        except ImportError:
            if configured == "faster-whisper":
                raise RuntimeError("whisper_backend='faster-whisper' requested, but faster-whisper is not installed (`pip install '.[faster-whisper]'`).")
    return "none"


def _filter_segments(raw_segments: list[dict[str, Any]]) -> tuple[str, list[tuple[float, float, str]]]:
    segments: list[tuple[float, float, str]] = []
    texts: list[str] = []
    recent_norm: list[str] = []
    for seg in raw_segments:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        if float(seg.get("no_speech_prob") or 0.0) > 0.62:
            continue
        if float(seg.get("avg_logprob") or 0.0) < -0.95:
            continue
        if float(seg.get("compression_ratio") or 0.0) > 2.1:
            continue
        if _is_hallucinated_text(txt):
            continue
        norm = re.sub(r"\W+", " ", txt.lower()).strip()
        if norm and recent_norm.count(norm) >= 2:
            continue
        recent_norm.append(norm)
        if len(recent_norm) > 5:
            recent_norm.pop(0)

        s = round(float(seg.get("start") or 0.0), 2)
        e = round(float(seg.get("end") or s), 2)
        segments.append((s, e, txt))
        texts.append(txt)
    return " ".join(texts).strip(), segments


def transcribe_video_local(
    path: Path,
    *,
    backend: str,
    whisper_model: str,
    language: str | None = "en",
    duration_sec: float = 0.0,
    max_audio_sec: int = 240,
    skip_patterns: list[str] | None = None,
    skip_min_duration_sec: float = 120.0,
) -> tuple[str, list[tuple[float, float, str]]]:
    """Extract 16k mono WAV and transcribe locally via mlx-whisper or faster-whisper."""
    if backend == "none":
        return "", []

    for pat in skip_patterns or []:
        if re.match(pat, path.name, re.IGNORECASE) and duration_sec > skip_min_duration_sec:
            return "", []

    ffmpeg = resolve_binary("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="lvsi_aud_") as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(path)]
        if max_audio_sec > 0 and duration_sec > max_audio_sec:
            cmd.extend(["-t", str(max_audio_sec)])
        cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-af", "highpass=f=90", "-f", "wav", str(wav_path)])
        subprocess.run(cmd, check=True, timeout=60)
        if not wav_path.exists() or wav_path.stat().st_size < 1000:
            return "", []

        if backend == "mlx":
            import mlx_whisper

            kwargs: dict[str, Any] = {
                "path_or_hf_repo": whisper_model or DEFAULT_WHISPER_MODEL_MLX,
                "temperature": 0.0,
                "compression_ratio_threshold": 2.0,
                "logprob_threshold": -0.85,
                "no_speech_threshold": 0.58,
                "condition_on_previous_text": False,
            }
            if language:
                kwargs["language"] = language
            res = mlx_whisper.transcribe(str(wav_path), **kwargs)
            return _filter_segments(res.get("segments") or [])

        if backend == "faster-whisper":
            from faster_whisper import WhisperModel

            model_id = whisper_model
            if "/" in model_id and model_id.startswith("mlx-community/"):
                model_id = DEFAULT_WHISPER_MODEL_FASTER
            model = _FASTER_WHISPER_CACHE.get(model_id)
            if model is None:
                model = WhisperModel(model_id, device="auto", compute_type="default")
                _FASTER_WHISPER_CACHE[model_id] = model
            seg_iter, _ = model.transcribe(
                str(wav_path),
                language=language or None,
                temperature=0.0,
                compression_ratio_threshold=2.0,
                log_prob_threshold=-0.85,
                no_speech_threshold=0.58,
                condition_on_previous_text=False,
            )
            raw = [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "no_speech_prob": s.no_speech_prob,
                    "avg_logprob": s.avg_logprob,
                    "compression_ratio": s.compression_ratio,
                }
                for s in seg_iter
            ]
            return _filter_segments(raw)

    return "", []


def discover_files(
    roots: list[Path],
    *,
    tier_filter: str = "all",
    archive_folders: list[str] | None = None,
    project_regex: re.Pattern[str] | None = None,
    exclude_dir: Path | None = None,
) -> list[tuple[str, Path, str, str]]:
    """Return list of (rel_path, abs_path, media_type, tier)."""
    found: list[tuple[str, Path, str, str]] = []
    excl = exclude_dir.resolve() if exclude_dir else None

    for root in roots:
        if not root.exists():
            continue
        root = root.resolve()
        prefix = "" if len(roots) == 1 else f"{root.name}/"
        for dirpath, dirnames, filenames in os.walk(root):
            cur_dir = Path(dirpath).resolve()
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not d.startswith(".") and (excl is None or (cur_dir / d).resolve() != excl)
            )
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                fp = Path(dirpath) / fn
                ext = fp.suffix.lower()
                if ext in IMAGE_EXTS:
                    mtype = "image"
                elif ext in VIDEO_EXTS:
                    mtype = "video"
                else:
                    continue
                rel = prefix + str(fp.relative_to(root))
                tier, _, _, _ = classify_path(rel, archive_folders=archive_folders, project_regex=project_regex)
                if tier_filter != "all" and tier != tier_filter:
                    continue
                found.append((rel, fp, mtype, tier))
    return found


def sync_catalog(
    paths: IndexPaths,
    *,
    roots: list[Path] | None = None,
    tier_filter: str = "all",
    batch_size: int = 64,
    skip_transcribe: bool = False,
    device: str = "auto",
    vision: Any | None = None,
    verbose: bool = True,
) -> dict[str, int]:
    """Incrementally index new/modified media and remove deleted items."""
    t0 = time.time()
    cfg = load_config(paths)
    if roots is None:
        roots = [Path(r).expanduser().resolve() for r in cfg.get("roots", []) if r]
    if not roots:
        raise ValueError("No media roots configured. Run `lvsi init /path/to/media` or pass `--root /path/to/media`.")

    archive_folders = cfg.get("archive_folders", DEFAULT_ARCHIVE_FOLDERS)
    proj_re = re.compile(cfg.get("project_dir_regex") or DEFAULT_PROJECT_DIR_REGEX, re.IGNORECASE)

    conn = get_conn(paths.db_path)
    init_db(
        conn,
        embed_model=f"{cfg['embed_model']}:{cfg['embed_pretrained']}",
        embed_dim=int(cfg.get("embed_dim", 768)),
    )

    # 1. Scan disk
    if verbose:
        print(f"[scan] Walking {[str(r) for r in roots]} (tier={tier_filter})...", flush=True)
    disk_items = discover_files(
        roots,
        tier_filter=tier_filter,
        archive_folders=archive_folders,
        project_regex=proj_re,
        exclude_dir=paths.index_dir,
    )
    disk_map = {rel: (fp, mtype, tier) for rel, fp, mtype, tier in disk_items}

    # 2. Load existing DB state
    existing_rows = conn.execute(
        "SELECT id, rel_path, size_bytes, mtime_ns, tier, status, content_hash FROM media"
    ).fetchall()
    existing_by_rel = {r["rel_path"]: r for r in existing_rows}
    canonical_by_hash: dict[str, int] = {}
    for r in existing_rows:
        if r["status"] == "indexed" and r["content_hash"] not in canonical_by_hash:
            canonical_by_hash[r["content_hash"]] = r["id"]

    # 3. Clean deleted files within selected tier filter
    deleted_count = 0
    for rel, row in existing_by_rel.items():
        if tier_filter != "all" and row["tier"] != tier_filter:
            continue
        if rel not in disk_map:
            delete_media_by_id(conn, row["id"], thumbs_dir=paths.thumbs_dir)
            deleted_count += 1
    if deleted_count:
        conn.commit()

    # 4. Diff new/modified files
    to_process_videos: list[tuple[str, Path, str, int, int]] = []
    to_process_images: list[tuple[str, Path, str, int, int]] = []
    skipped = 0

    for rel, (fp, mtype, tier) in disk_map.items():
        try:
            st = fp.stat()
        except OSError:
            continue
        prev = existing_by_rel.get(rel)
        if (
            prev is not None
            and prev["status"] == "indexed"
            and prev["size_bytes"] == st.st_size
            and prev["mtime_ns"] == st.st_mtime_ns
        ):
            skipped += 1
            continue
        if mtype == "video":
            to_process_videos.append((rel, fp, tier, st.st_size, st.st_mtime_ns))
        else:
            to_process_images.append((rel, fp, tier, st.st_size, st.st_mtime_ns))

    if verbose:
        print(
            f"[diff] total_on_disk={len(disk_map)} | unchanged={skipped} | deleted={deleted_count} | "
            f"new_videos={len(to_process_videos)} | new_images={len(to_process_images)}",
            flush=True,
        )

    if not to_process_videos and not to_process_images:
        conn.close()
        return {
            "skipped": skipped,
            "deleted": deleted_count,
            "videos_indexed": 0,
            "images_indexed": 0,
            "duplicates_linked": 0,
            "errors": 0,
        }

    # 5. Load VisionEngine once
    if vision is None:
        taxonomy = load_taxonomy(cfg, index_dir=paths.index_dir)
        if verbose:
            print(
                f"[model] Loading {cfg['embed_model']} ({cfg['embed_pretrained']}) "
                f"[taxonomy={taxonomy.get('name', 'custom')}]...",
                flush=True,
            )
        vision = VisionEngine(
            cfg["embed_model"],
            cfg["embed_pretrained"],
            taxonomy=taxonomy,
            device=device,
        )

    embed_dim = int(getattr(vision, "embed_dim", cfg.get("embed_dim", 768)))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embed_dim', ?)", (str(embed_dim),))
    conn.commit()
    vstore = VectorStore(paths.emb_path, dim=embed_dim)

    videos_indexed = 0
    images_indexed = 0
    duplicates_linked = 0
    errors = 0

    def clear_if_modified(rel: str) -> None:
        prev = existing_by_rel.get(rel)
        if prev is not None:
            delete_media_by_id(conn, prev["id"], thumbs_dir=paths.thumbs_dir)

    # 6. Process Videos
    whisper_backend = "none" if skip_transcribe else detect_whisper_backend(cfg.get("whisper_backend", "auto"))
    if to_process_videos and not skip_transcribe and whisper_backend == "none" and verbose:
        print(
            "[whisper] No local Whisper backend installed; skipping audio transcription. "
            "Install `pip install '.[mlx]'` (Apple Silicon) or `pip install '.[faster-whisper]'`.",
            flush=True,
        )

    whisper_model = cfg.get("whisper_model", DEFAULT_WHISPER_MODEL_MLX)
    whisper_lang = cfg.get("whisper_language", "en")
    max_audio_sec = int(cfg.get("max_audio_sec", 240))
    skip_patterns = cfg.get("skip_transcribe_patterns", [])
    skip_min_dur = float(cfg.get("skip_transcribe_min_duration_sec", 120))

    for idx, (rel, fp, tier, size, mtime_ns) in enumerate(to_process_videos, 1):
        clear_if_modified(rel)
        _, collection, project_id, project_label = classify_path(
            rel, archive_folders=archive_folders, project_regex=proj_re
        )
        chash = fast_content_hash(fp, size)

        if chash in canonical_by_hash:
            canon_id = canonical_by_hash[chash]
            canon = conn.execute("SELECT * FROM media WHERE id = ?", (canon_id,)).fetchone()
            if canon is not None:
                cur = conn.execute(
                    """
                    INSERT INTO media (
                        rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                        size_bytes, mtime_ns, content_hash, duplicate_of, width, height, orientation,
                        rotation, duration_sec, fps, has_audio, captured_at, thumb_path, transcript,
                        tags_best_json, tags_scores_json, tags_text, status
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'indexed')
                    """,
                    (
                        rel, str(fp), "video", tier, collection, project_id, project_label,
                        size, mtime_ns, chash, canon_id, canon["width"], canon["height"], canon["orientation"],
                        canon["rotation"], canon["duration_sec"], canon["fps"], canon["has_audio"],
                        canon["captured_at"], canon["thumb_path"], canon["transcript"],
                        canon["tags_best_json"], canon["tags_scores_json"], canon["tags_text"],
                    ),
                )
                mid = cur.lastrowid
                replace_media_tags(
                    conn,
                    mid,
                    json.loads(canon["tags_best_json"] or "{}"),
                    json.loads(canon["tags_scores_json"] or "{}"),
                )
                upsert_fts_for_media(conn, mid)
                conn.commit()
                duplicates_linked += 1
                if verbose:
                    print(f"  [vid {idx}/{len(to_process_videos)}] DUPLICATE linked -> {fp.name}", flush=True)
                continue

        try:
            meta = probe_video(fp)
            frames = extract_video_keyframes(
                fp, meta["duration_sec"], max_frames=24 if meta["duration_sec"] > 300 else 16
            )
            orient = orientation_from_wh(meta["width"], meta["height"])
            captured = meta["captured_at"] or infer_date_from_name(fp.name)

            vecs = (
                vision.encode_pil_batch([im for _, im in frames])
                if frames
                else np.zeros((0, embed_dim), dtype=np.float32)
            )
            if len(vecs) > 0:
                mean_vec = vecs.mean(axis=0, keepdims=True)
                mean_vec = mean_vec / np.maximum(np.linalg.norm(mean_vec, axis=1, keepdims=True), 1e-8)
                tag_info = vision.auto_tag(mean_vec)[0]
            else:
                tag_info = {"best": {}, "scores": {}, "tags_text": ""}

            transcript = ""
            segments: list[tuple[float, float, str]] = []
            if meta["has_audio"] and whisper_backend != "none":
                try:
                    transcript, segments = transcribe_video_local(
                        fp,
                        backend=whisper_backend,
                        whisper_model=whisper_model,
                        language=whisper_lang,
                        duration_sec=meta["duration_sec"],
                        max_audio_sec=max_audio_sec,
                        skip_patterns=skip_patterns,
                        skip_min_duration_sec=skip_min_dur,
                    )
                except Exception as te:
                    if verbose:
                        print(f"    [whisper warn] {fp.name}: {te}", flush=True)

            cur = conn.execute(
                """
                INSERT INTO media (
                    rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                    size_bytes, mtime_ns, content_hash, width, height, orientation,
                    rotation, duration_sec, fps, has_audio, captured_at, transcript,
                    tags_best_json, tags_scores_json, tags_text, status
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'indexed')
                """,
                (
                    rel, str(fp), "video", tier, collection, project_id, project_label,
                    size, mtime_ns, chash, meta["width"], meta["height"], orient,
                    meta["rotation"], meta["duration_sec"], meta["fps"], meta["has_audio"],
                    captured, transcript, json.dumps(tag_info["best"]), json.dumps(tag_info["scores"]),
                    tag_info["tags_text"],
                ),
            )
            mid = cur.lastrowid

            thumb_p = paths.thumbs_dir / f"vid_{mid:06d}.jpg"
            save_contact_sheet(frames, thumb_p)
            conn.execute("UPDATE media SET thumb_path = ? WHERE id = ?", (str(thumb_p), mid))

            if len(vecs) > 0:
                start_row = vstore.append(vecs)
                conn.executemany(
                    "INSERT INTO embeddings(vec_row, media_id, timestamp_sec, active) VALUES (?, ?, ?, 1)",
                    [(start_row + i, mid, frames[i][0]) for i in range(len(frames))],
                )

            replace_media_tags(conn, mid, tag_info["best"], tag_info["scores"])
            replace_video_segments(conn, mid, segments)
            upsert_fts_for_media(conn, mid)
            conn.commit()
            canonical_by_hash[chash] = mid
            videos_indexed += 1

            if verbose:
                snip = (transcript[:65] + "...") if len(transcript) > 65 else (transcript or "(no speech)")
                top_tags = "/".join(list(tag_info["best"].values())[:2]) or "-"
                print(
                    f"  [vid {idx}/{len(to_process_videos)}] {fp.name} ({meta['duration_sec']}s, {orient}, "
                    f"{len(frames)} kf) | {top_tags} | {snip}",
                    flush=True,
                )
        except Exception as e:
            errors += 1
            conn.execute(
                """
                INSERT INTO media (
                    rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                    size_bytes, mtime_ns, content_hash, status, error_msg
                ) VALUES (?,?,?,?,?,?,?,?,?,?,'error',?)
                """,
                (rel, str(fp), "video", tier, collection, project_id, project_label, size, mtime_ns, chash, str(e)[:300]),
            )
            conn.commit()
            if verbose:
                print(f"  [vid ERROR] {fp.name}: {e}", flush=True)

    # 7. Process Images in parallel-decoded GPU batches
    if to_process_images:
        to_process_images.sort(key=lambda x: (0 if x[2] == "primary" else 1, x[0]))
        total_imgs = len(to_process_images)
        t_img0 = time.time()

        def decode_one(item: tuple[str, Path, str, int, int]):
            rel, fp, tier, size, mtime_ns = item
            chash = fast_content_hash(fp, size)
            try:
                rgb, w, h, cap = load_image_rgb(str(fp))
                return (rel, fp, tier, size, mtime_ns, chash, rgb, w, h, cap, None)
            except Exception as e:
                return (rel, fp, tier, size, mtime_ns, chash, None, 0, 0, "", str(e)[:300])

        with ThreadPoolExecutor(max_workers=8) as pool:
            for b_start in range(0, total_imgs, batch_size):
                batch = to_process_images[b_start : b_start + batch_size]
                decoded = list(pool.map(decode_one, batch))

                embed_items = []
                embed_pils = []
                batch_seen_hashes: set[str] = set()
                batch_deferred_dupes = []

                for rel, fp, tier, size, mtime_ns, chash, rgb, w, h, cap, err in decoded:
                    clear_if_modified(rel)
                    _, collection, project_id, project_label = classify_path(
                        rel, archive_folders=archive_folders, project_regex=proj_re
                    )

                    if err is not None or rgb is None:
                        errors += 1
                        conn.execute(
                            """
                            INSERT INTO media (
                                rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                                size_bytes, mtime_ns, content_hash, status, error_msg
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,'error',?)
                            """,
                            (rel, str(fp), "image", tier, collection, project_id, project_label, size, mtime_ns, chash, err or "decode failed"),
                        )
                        continue

                    if chash in canonical_by_hash:
                        batch_deferred_dupes.append((rel, fp, tier, collection, project_id, project_label, size, mtime_ns, chash))
                        continue

                    if chash in batch_seen_hashes:
                        batch_deferred_dupes.append((rel, fp, tier, collection, project_id, project_label, size, mtime_ns, chash))
                        continue

                    batch_seen_hashes.add(chash)
                    embed_items.append(
                        (rel, fp, tier, collection, project_id, project_label, size, mtime_ns, chash, w, h, cap)
                    )
                    embed_pils.append(rgb)

                if embed_pils:
                    vecs = vision.encode_pil_batch(embed_pils)
                    tag_infos = vision.auto_tag(vecs)
                    start_row = vstore.append(vecs)

                    emb_rows = []
                    for i, item in enumerate(embed_items):
                        rel, fp, tier, collection, project_id, project_label, size, mtime_ns, chash, w, h, cap = item
                        tinfo = tag_infos[i]
                        orient = orientation_from_wh(w, h)
                        captured = cap or infer_date_from_name(fp.name)
                        cur = conn.execute(
                            """
                            INSERT INTO media (
                                rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                                size_bytes, mtime_ns, content_hash, width, height, orientation,
                                captured_at, tags_best_json, tags_scores_json, tags_text, status
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'indexed')
                            """,
                            (
                                rel, str(fp), "image", tier, collection, project_id, project_label,
                                size, mtime_ns, chash, w, h, orient,
                                captured, json.dumps(tinfo["best"]), json.dumps(tinfo["scores"]), tinfo["tags_text"],
                            ),
                        )
                        mid = cur.lastrowid
                        emb_rows.append((start_row + i, mid, None))
                        replace_media_tags(conn, mid, tinfo["best"], tinfo["scores"])
                        upsert_fts_for_media(conn, mid)
                        canonical_by_hash[chash] = mid
                        images_indexed += 1

                    conn.executemany(
                        "INSERT INTO embeddings(vec_row, media_id, timestamp_sec, active) VALUES (?, ?, ?, 1)",
                        emb_rows,
                    )

                for rel, fp, tier, collection, project_id, project_label, size, mtime_ns, chash in batch_deferred_dupes:
                    canon_id = canonical_by_hash.get(chash)
                    if canon_id is None:
                        continue
                    canon = conn.execute("SELECT * FROM media WHERE id = ?", (canon_id,)).fetchone()
                    if canon is None:
                        continue
                    cur = conn.execute(
                        """
                        INSERT INTO media (
                            rel_path, abs_path, media_type, tier, collection, project_id, project_label,
                            size_bytes, mtime_ns, content_hash, duplicate_of, width, height, orientation,
                            captured_at, tags_best_json, tags_scores_json, tags_text, status
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'indexed')
                        """,
                        (
                            rel, str(fp), "image", tier, collection, project_id, project_label,
                            size, mtime_ns, chash, canon_id, canon["width"], canon["height"], canon["orientation"],
                            canon["captured_at"], canon["tags_best_json"], canon["tags_scores_json"], canon["tags_text"],
                        ),
                    )
                    mid = cur.lastrowid
                    replace_media_tags(
                        conn,
                        mid,
                        json.loads(canon["tags_best_json"] or "{}"),
                        json.loads(canon["tags_scores_json"] or "{}"),
                    )
                    upsert_fts_for_media(conn, mid)
                    duplicates_linked += 1

                conn.commit()
                done = min(b_start + batch_size, total_imgs)
                if verbose and (done % 512 == 0 or done == total_imgs):
                    elapsed = max(time.time() - t_img0, 0.1)
                    rate = done / elapsed
                    eta = (total_imgs - done) / max(rate, 0.1)
                    print(
                        f"  [img {done}/{total_imgs}] {rate:.1f} img/s | indexed={images_indexed} "
                        f"dupes={duplicates_linked} err={errors} | ETA {eta:.0f}s",
                        flush=True,
                    )

    conn.close()
    total_time = time.time() - t0
    if verbose:
        print(
            f"[done] Sync complete in {total_time:.1f}s | videos={videos_indexed} images={images_indexed} "
            f"dupes={duplicates_linked} skipped={skipped} deleted={deleted_count} errors={errors}",
            flush=True,
        )
    return {
        "skipped": skipped,
        "deleted": deleted_count,
        "videos_indexed": videos_indexed,
        "images_indexed": images_indexed,
        "duplicates_linked": duplicates_linked,
        "errors": errors,
    }


def retag_catalog(
    paths: IndexPaths,
    *,
    device: str = "auto",
    vision: Any | None = None,
    verbose: bool = True,
) -> dict[str, int]:
    """Recompute zero-shot tags for all indexed media directly from embeddings.f16 (no re-decoding)."""
    t0 = time.time()
    cfg = load_config(paths)
    taxonomy = load_taxonomy(cfg, index_dir=paths.index_dir)

    conn = get_conn(paths.db_path)
    init_db(conn)
    dim = get_meta_embed_dim(conn, int(cfg.get("embed_dim", 768)))
    vstore = VectorStore(paths.emb_path, dim=dim)
    mat = vstore.memmap()

    if vision is None:
        vision = VisionEngine(
            cfg["embed_model"],
            cfg["embed_pretrained"],
            taxonomy=taxonomy,
            device=device,
        )

    # Group active embedding rows per canonical media_id
    emb_by_media: dict[int, list[int]] = {}
    for er in conn.execute("SELECT vec_row, media_id FROM embeddings WHERE active = 1 ORDER BY vec_row"):
        if er["vec_row"] < len(mat):
            emb_by_media.setdefault(int(er["media_id"]), []).append(int(er["vec_row"]))

    media_ids = list(emb_by_media.keys())
    if not media_ids:
        conn.close()
        return {"retagged": 0, "duplicates_updated": 0}

    # Compute mean normalized vector per media item
    mean_vecs = np.empty((len(media_ids), dim), dtype=np.float32)
    for i, mid in enumerate(media_ids):
        rows = emb_by_media[mid]
        if len(rows) == 1:
            mean_vecs[i] = mat[rows[0]].astype(np.float32)
        else:
            v = mat[rows].astype(np.float32).mean(axis=0)
            mean_vecs[i] = v / max(float(np.linalg.norm(v)), 1e-8)

    tag_infos = vision.auto_tag(mean_vecs)
    for mid, tinfo in zip(media_ids, tag_infos):
        conn.execute(
            "UPDATE media SET tags_best_json = ?, tags_scores_json = ?, tags_text = ? WHERE id = ?",
            (json.dumps(tinfo["best"]), json.dumps(tinfo["scores"]), tinfo["tags_text"], mid),
        )
        replace_media_tags(conn, mid, tinfo["best"], tinfo["scores"])
        upsert_fts_for_media(conn, mid)

    # Propagate updated tags to linked duplicates
    dupes_updated = 0
    for dup in conn.execute("SELECT id, duplicate_of FROM media WHERE duplicate_of IS NOT NULL"):
        canon = conn.execute(
            "SELECT tags_best_json, tags_scores_json, tags_text FROM media WHERE id = ?",
            (dup["duplicate_of"],),
        ).fetchone()
        if canon is None:
            continue
        conn.execute(
            "UPDATE media SET tags_best_json = ?, tags_scores_json = ?, tags_text = ? WHERE id = ?",
            (canon["tags_best_json"], canon["tags_scores_json"], canon["tags_text"], dup["id"]),
        )
        replace_media_tags(
            conn,
            dup["id"],
            json.loads(canon["tags_best_json"] or "{}"),
            json.loads(canon["tags_scores_json"] or "{}"),
        )
        upsert_fts_for_media(conn, dup["id"])
        dupes_updated += 1

    conn.commit()
    conn.close()
    if verbose:
        print(
            f"[retag] Updated {len(media_ids)} unique assets (+{dupes_updated} duplicates) "
            f"with taxonomy '{taxonomy.get('name', 'custom')}' in {time.time() - t0:.2f}s",
            flush=True,
        )
    return {"retagged": len(media_ids), "duplicates_updated": dupes_updated}
