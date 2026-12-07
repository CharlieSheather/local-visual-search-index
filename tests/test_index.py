"""Fast unit and integration tests for local-visual-search-index (no model download required)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from local_visual_search.cli import main as cli_main
from local_visual_search.config import IndexPaths, default_config, load_preset, save_config
from local_visual_search.db import VectorStore, compact_store, get_conn, init_db
from local_visual_search.indexer import classify_path, retag_catalog, sync_catalog
from local_visual_search.search import (
    find_before_after_projects,
    render_search_contact_sheet,
    search_catalog,
)


class FakeVisionEngine:
    """Deterministic 8-dim stub embedder keyed on mean RGB color so tests run in <1s offline."""

    embed_dim = 8

    def __init__(self, taxonomy: dict[str, Any] | None = None):
        self.taxonomy = taxonomy or load_preset("local-services")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.zeros(self.embed_dim, dtype=np.float32)
            if "red" in low or "dirty" in low or "before" in low:
                v[0] = 1.0
            elif "green" in low or "clean" in low or "after" in low:
                v[1] = 1.0
            elif "blue" in low or "split" in low:
                v[2] = 1.0
            else:
                v[3] = 1.0
            vecs.append(v)
        return np.stack(vecs)

    def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
        vecs = []
        for im in images:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1))  # R, G, B
            v = np.zeros(self.embed_dim, dtype=np.float32)
            dom = int(np.argmax(mean_rgb))
            v[dom] = 1.0
            vecs.append(v)
        return np.stack(vecs) if vecs else np.zeros((0, self.embed_dim), dtype=np.float32)

    def auto_tag(self, vecs: np.ndarray) -> list[dict[str, Any]]:
        groups = self.taxonomy.get("groups") or {}
        if not groups:
            return [{"best": {}, "scores": {}, "tags_text": ""} for _ in range(len(vecs))]
        out = []
        for row in vecs:
            if "condition" in groups:
                # Map R->dirty_or_before, G->clean_or_after, B->half_done_split
                scores = {
                    "condition": {
                        "dirty_or_before": round(float(row[0]), 4),
                        "clean_or_after": round(float(row[1]), 4),
                        "half_done_split": round(float(row[2]), 4),
                        "damaged_or_worn": 0.05,
                        "neutral_condition": 0.01,
                    },
                    "shot_type": {
                        "wide_property_or_drone": 0.45,
                        "closeup_detail": 0.2,
                    },
                }
                top_cond = max(scores["condition"].items(), key=lambda kv: kv[1])[0]
                best = {"condition": top_cond, "shot_type": "wide_property_or_drone"}
                tags_text = f"{top_cond} wide_property_or_drone"
            else:
                best = {"shot_type": "wide_establishing"}
                scores = {"shot_type": {"wide_establishing": 0.5}}
                tags_text = "wide_establishing"
            out.append({"best": best, "scores": scores, "tags_text": tags_text})
        return out


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (200, 300)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")


def test_classify_path_generic_projects() -> None:
    tier, col, pid, plbl = classify_path("Jobs/Job 42 - 12 Oak St - a1b2c3d4/photo.jpg")
    assert tier == "archive"
    assert col == "Jobs"
    assert pid == "42"
    assert plbl == "12 Oak St"

    tier2, col2, pid2, _ = classify_path("Marketing/hero.jpg")
    assert tier2 == "primary"
    assert col2 == "Marketing"
    assert pid2 == ""


def test_incremental_sync_dedup_search_retag_and_compact(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    index_dir = tmp_path / ".lvsi"
    paths = IndexPaths.from_dir(index_dir)

    cfg = default_config(roots=[media_root], preset="local-services")
    cfg["embed_dim"] = 8
    save_config(paths, cfg)

    # Create primary + archive job folder images + 1 exact duplicate
    _make_img(media_root / "Hero" / "red_before.jpg", (230, 30, 30), size=(200, 320))
    _make_img(media_root / "Hero" / "green_after.jpg", (30, 230, 30), size=(320, 200))
    # Exact duplicate of red_before.jpg
    dup_path = media_root / "Hero" / "red_before_copy.jpg"
    dup_path.write_bytes((media_root / "Hero" / "red_before.jpg").read_bytes())

    # Project folder with 4 photos (before, after, split, extra)
    proj = media_root / "Jobs" / "Job 101 - Maple Ave"
    _make_img(proj / "01_dirty.jpg", (220, 20, 20))
    _make_img(proj / "02_split.jpg", (20, 20, 220))
    _make_img(proj / "03_clean.jpg", (20, 220, 20))
    _make_img(proj / "04_clean2.jpg", (25, 210, 25))

    vision = FakeVisionEngine(load_preset("local-services"))

    # 1. Initial sync
    res1 = sync_catalog(paths, vision=vision, verbose=False)
    assert res1["images_indexed"] == 6
    assert res1["duplicates_linked"] == 1
    assert res1["errors"] == 0

    # 2. No-op incremental sync
    res2 = sync_catalog(paths, vision=vision, verbose=False)
    assert res2["skipped"] == 7
    assert res2["images_indexed"] == 0

    # 3. Visual search + structured filter + contact sheet
    hits = search_catalog(
        paths,
        query="clean green after",
        mode="visual",
        filters={"condition": "clean_or_after"},
        vision=vision,
    )
    assert len(hits) >= 1
    assert all(h["categories"]["condition"] == "clean_or_after" for h in hits)

    cs_out = tmp_path / "contact.jpg"
    render_search_contact_sheet(hits, cs_out)
    assert cs_out.exists() and cs_out.stat().st_size > 1000

    # 4. Before & After pairing
    pairs = find_before_after_projects(paths, min_photos=4)
    assert len(pairs) == 1
    assert pairs[0]["project_id"] == "101"
    assert pairs[0]["project_label"] == "Maple Ave"
    assert "01_dirty.jpg" in pairs[0]["best_before"]["abs_path"]
    assert "02_split.jpg" in pairs[0]["best_split"]["abs_path"]

    # 5. Retag from stored embeddings with a different taxonomy
    cfg["taxonomy_preset"] = "general"
    save_config(paths, cfg)
    retag_res = retag_catalog(paths, vision=FakeVisionEngine(load_preset("general")), verbose=False)
    assert retag_res["retagged"] == 6
    assert retag_res["duplicates_updated"] == 1

    # 6. Delete a file, re-sync, and compact embeddings.f16
    (media_root / "Hero" / "green_after.jpg").unlink()
    res3 = sync_catalog(paths, vision=vision, verbose=False)
    assert res3["deleted"] == 1

    comp = compact_store(paths)
    assert comp["compacted"] is True
    assert comp["before_rows"] == 6
    assert comp["after_rows"] == 5

    # Ensure compact is idempotent
    comp2 = compact_store(paths)
    assert comp2["compacted"] is False


def test_cli_init_presets_and_stats(tmp_path: Path, capsys) -> None:
    media_root = tmp_path / "photos"
    media_root.mkdir()
    index_dir = tmp_path / "idx"

    cli_main(["--index-dir", str(index_dir), "init", str(media_root), "--preset", "local-services", "--json"])
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["taxonomy"] == "local-services"
    assert str(media_root.resolve()) in init_out["roots"]

    cli_main(["presets", "--json"])
    presets_out = json.loads(capsys.readouterr().out)
    names = {p["name"] for p in presets_out}
    assert {"general", "local-services", "real-estate"}.issubset(names)

    cli_main(["--index-dir", str(index_dir), "stats"])
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["total_media"] == 0
    assert stats_out["taxonomy_preset"] == "local-services"
