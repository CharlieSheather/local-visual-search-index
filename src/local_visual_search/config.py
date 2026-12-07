"""Configuration, path resolution, and taxonomy preset loading."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

DEFAULT_INDEX_DIRNAME = ".lvsi"
ENV_INDEX_DIR = "LVSI_INDEX_DIR"

DEFAULT_EMBED_MODEL = "ViT-B-16-SigLIP"
DEFAULT_EMBED_PRETRAINED = "webli"
DEFAULT_EMBED_DIM = 768
DEFAULT_WHISPER_MODEL_MLX = "mlx-community/whisper-large-v3-turbo"
DEFAULT_WHISPER_MODEL_FASTER = "large-v3-turbo"

DEFAULT_ARCHIVE_FOLDERS = ["jobs", "archive", "projects"]
DEFAULT_PROJECT_DIR_REGEX = (
    r"^(?:Job|Project)\s+([^\s-]+)\s*-\s*([^-]+?)(?:\s*-\s*[0-9a-f-]{8,})?$"
)
DEFAULT_SKIP_TRANSCRIBE_PATTERNS = [r"^GX\d+"]


@dataclass(frozen=True)
class IndexPaths:
    index_dir: Path
    db_path: Path
    emb_path: Path
    thumbs_dir: Path
    config_path: Path

    @classmethod
    def from_dir(cls, index_dir: Path) -> IndexPaths:
        d = index_dir.resolve()
        return cls(
            index_dir=d,
            db_path=d / "media.db",
            emb_path=d / "embeddings.f16",
            thumbs_dir=d / "thumbs",
            config_path=d / "config.json",
        )


def resolve_index_dir(override: str | Path | None = None, *, for_init: bool = False) -> Path:
    """Resolve the .lvsi index directory from flag, env var, upward search, or CWD."""
    if override:
        return Path(override).expanduser().resolve()

    env_val = os.environ.get(ENV_INDEX_DIR, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    cwd = Path.cwd().resolve()
    if for_init:
        return cwd / DEFAULT_INDEX_DIRNAME

    # Walk upward from CWD to find an initialized .lvsi directory
    for parent in (cwd, *cwd.parents):
        candidate = parent / DEFAULT_INDEX_DIRNAME
        if (candidate / "config.json").exists() or (candidate / "media.db").exists():
            return candidate

    return cwd / DEFAULT_INDEX_DIRNAME


def default_config(
    roots: list[Path] | None = None,
    preset: str = "general",
    taxonomy_file: str = "",
) -> dict[str, Any]:
    return {
        "roots": [str(r.resolve()) for r in (roots or [])],
        "embed_model": DEFAULT_EMBED_MODEL,
        "embed_pretrained": DEFAULT_EMBED_PRETRAINED,
        "embed_dim": DEFAULT_EMBED_DIM,
        "whisper_backend": "auto",  # "auto" | "mlx" | "faster-whisper" | "none"
        "whisper_model": DEFAULT_WHISPER_MODEL_MLX,
        "whisper_language": "en",
        "max_audio_sec": 240,
        "skip_transcribe_patterns": list(DEFAULT_SKIP_TRANSCRIBE_PATTERNS),
        "skip_transcribe_min_duration_sec": 120,
        "archive_folders": list(DEFAULT_ARCHIVE_FOLDERS),
        "project_dir_regex": DEFAULT_PROJECT_DIR_REGEX,
        "taxonomy_preset": preset,
        "taxonomy_file": taxonomy_file,
    }


def load_config(paths: IndexPaths) -> dict[str, Any]:
    base = default_config()
    if paths.config_path.exists():
        stored = json.loads(paths.config_path.read_text(encoding="utf-8"))
        base.update(stored)
    return base


def save_config(paths: IndexPaths, cfg: dict[str, Any]) -> None:
    paths.index_dir.mkdir(parents=True, exist_ok=True)
    paths.config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def list_presets() -> list[dict[str, Any]]:
    """Return metadata for all built-in zero-shot taxonomy presets."""
    presets_dir = resources.files("local_visual_search.presets")
    out: list[dict[str, Any]] = []
    for entry in sorted(presets_dir.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".json"):
            data = json.loads(entry.read_text(encoding="utf-8"))
            out.append(data)
    return out


def load_preset(name: str) -> dict[str, Any]:
    """Load a built-in preset by name, or return an empty taxonomy for 'none'."""
    if not name or name.lower() == "none":
        return {"name": "none", "description": "Zero-shot tagging disabled.", "groups": {}, "neutral_labels": []}
    presets_dir = resources.files("local_visual_search.presets")
    target = presets_dir.joinpath(f"{name}.json")
    if not target.is_file():
        available = [p["name"] for p in list_presets()]
        raise ValueError(f"Unknown preset '{name}'. Available presets: {', '.join(available)}, none")
    return json.loads(target.read_text(encoding="utf-8"))


def load_taxonomy(cfg: dict[str, Any], index_dir: Path | None = None) -> dict[str, Any]:
    """Load taxonomy from inline dict, custom JSON file, or built-in preset."""
    if isinstance(cfg.get("taxonomy"), dict):
        return cfg["taxonomy"]
    tax_file = (cfg.get("taxonomy_file") or "").strip()
    if tax_file:
        p = Path(tax_file).expanduser()
        if not p.is_absolute() and index_dir is not None:
            cand = index_dir / p
            if cand.exists():
                p = cand
        if not p.exists():
            raise FileNotFoundError(f"Custom taxonomy file not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))
    return load_preset(cfg.get("taxonomy_preset", "general"))


def resolve_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe on PATH or common Homebrew/Unix install locations."""
    found = shutil.which(name)
    if found:
        return found
    for fallback in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}", f"/usr/bin/{name}"):
        if Path(fallback).exists():
            return fallback
    raise FileNotFoundError(
        f"'{name}' not found on PATH. Install FFmpeg first (e.g. `brew install ffmpeg` on macOS "
        f"or `sudo apt install ffmpeg` on Ubuntu/Debian)."
    )
