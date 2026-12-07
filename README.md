# Local Visual Search Index (`lvsi`)

A **100% local, incremental AI search index** for large photo and video libraries (25,000+ assets, zero cloud uploads, zero API costs). Designed for both **humans** and **AI agents** searching raw footage, job archives, and marketing libraries via CLI.

- **Semantic visual search** across images (`JPG`, `PNG`, `WEBP`, `HEIC`, `AVIF`) and extracted video keyframes using **`ViT-B-16-SigLIP`** (`open_clip_torch`) on Apple Silicon (`mps`), NVIDIA (`cuda`), or CPU.
- **Local spoken-word search** for videos using **`mlx-whisper`** (Apple Silicon) or **`faster-whisper`** (CUDA/CPU), with timestamped transcript segments and anti-hallucination filters for noisy outdoor/equipment audio.
- **Instant incremental sync** — tracks `(rel_path, size_bytes, mtime_ns)` and fast `blake2b` content hashes. Adding new files indexes only what changed; unchanged libraries skip in seconds; duplicates link automatically without re-embedding; deletions clean up cleanly.
- **Pluggable zero-shot auto-tagging** — ships with built-in presets (`general`, `local-services`, `real-estate`, or `none`) and supports custom JSON taxonomies. Switch taxonomies anytime with `lvsi retag` in seconds without re-decoding files.
- **AI-agent native** — every command supports `--json`, and `lvsi search --contact-sheet hits.jpg` renders a numbered visual thumbnail grid so multimodal agents can inspect the top 12 hits in a single image read.

---

## Architecture

```mermaid
flowchart LR
    M["Media Folders<br/>(Images + Videos)"] --> S["lvsi sync<br/>(Incremental Diff + Dedup)"]
    S --> V["VisionEngine<br/>(SigLIP on MPS/CUDA/CPU)"]
    S --> W["Local Whisper<br/>(mlx-whisper / faster-whisper)"]
    V --> E[".lvsi/embeddings.f16<br/>(Append-only float16 matrix)"]
    V --> DB[".lvsi/media.db<br/>(SQLite + FTS5 + media_tags)"]
    W --> DB
    Q["lvsi search / before-after"] --> E
    Q --> DB
    Q --> OUT["--json + --contact-sheet.jpg"]
```

Everything lives inside a single `.lvsi/` directory (defaulting to the current workspace, or overridden with `--index-dir` / `LVSI_INDEX_DIR`):

```text
.lvsi/
├── config.json      # Media roots, model settings, taxonomy preset/file
├── media.db         # SQLite + FTS5 metadata, transcripts, tags, vector pointers
├── embeddings.f16   # Append-only L2-normalized float16 vector store (~1.5 KB/vector)
└── thumbs/          # Auto-generated keyframe contact sheets for indexed videos
```

---

## Installation

### Prerequisites
- **Python 3.10+**
- **FFmpeg** (required for video metadata, keyframe extraction, and audio transcription):
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`

### Quick Install

**macOS (Apple Silicon — recommended with `mlx-whisper`):**
```bash
git clone https://github.com/CharlieSheather/local-visual-search-index.git
cd local-visual-search-index
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[mlx]"
```

**Linux / Windows / CUDA (with `faster-whisper`):**
```bash
git clone https://github.com/CharlieSheather/local-visual-search-index.git
cd local-visual-search-index
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[faster-whisper]"
```

**Images only (no Whisper transcription):**
```bash
pip install -e .
```

Or run the bundled helper script (auto-detects Apple Silicon vs. other platforms):
```bash
./scripts/setup.sh
```

> **First run note:** The first `lvsi sync` downloads the open-source `ViT-B-16-SigLIP` weights (and Whisper weights if indexing videos with audio) into your local Hugging Face / OpenCLIP cache. Every subsequent run works 100% offline.

---

## Quickstart

```bash
# 1. Initialize an index pointing at one or more media folders
lvsi init ~/path/to/media --preset local-services

# 2. Index everything incrementally (only processes new/modified files on re-runs)
lvsi sync

# 3. Hybrid search (SigLIP visual + FTS5 transcript/path/tags) with a visual contact sheet
lvsi search "person explaining quality work on site" \
  --type video --has-speech --orientation vertical \
  --contact-sheet /tmp/hits.jpg --json

# 4. Pure visual search across tens of thousands of photos
lvsi search "dramatic half finished before and after comparison" \
  --type image --mode visual --limit 12 \
  --contact-sheet /tmp/visual_hits.jpg

# 5. Surface top Before & After project folders (with `local-services` preset)
lvsi before-after --limit 10 --json

# 6. Inspect one asset (full transcript with timestamps + tag scores)
lvsi info 42

# 7. Check catalog health and disk usage
lvsi stats
```

---

## CLI Reference

Global option (works on any subcommand): `--index-dir PATH` (or set `LVSI_INDEX_DIR`).

| Command | Purpose |
|---|---|
| `lvsi init [ROOTS...] [--preset NAME \| --taxonomy FILE]` | Create `.lvsi/config.json` and initialize SQLite schema. |
| `lvsi sync [--tier all\|primary\|archive] [--root DIR --save-root] [--skip-transcribe]` | Incrementally scan roots, index new/modified media, link exact duplicates, and prune deleted files. |
| `lvsi search [QUERY] [filters...] [--mode hybrid\|visual\|text] [--contact-sheet OUT.jpg] [--json]` | Run hybrid, visual-only, or FTS5 text/transcript search. |
| `lvsi retag [--preset NAME \| --taxonomy FILE]` | Re-compute zero-shot tags across the entire index directly from `embeddings.f16` (no image/video re-decoding). |
| `lvsi before-after [--min-photos 4] [--limit 15] [--json]` | Rank project folders by Before / After (and optional Split) visual contrast scores. |
| `lvsi info <id-or-path>` | Dump full JSON metadata, tag scores, keyframe timestamps, and timestamped Whisper transcript. |
| `lvsi stats` | Print DB/vector store sizes, counts by tier/type, duplicate counts, and tag distribution. |
| `lvsi compact` | Reclaim disk space in `embeddings.f16` and `VACUUM` SQLite after deleting many files. |
| `lvsi presets` | List built-in zero-shot taxonomy presets and all available `group=label` filter values. |

### Search Filters
- `--type`: `all` | `image` | `video`
- `--tier`: `all` | `primary` | `archive` (folders listed in `config.json` `archive_folders`, e.g., `Jobs/`, `Archive/`, `Projects/`)
- `--orientation`: `all` | `vertical` | `horizontal` | `square`
- `--collection SUBSTR`: Filter by top-level folder / collection name
- `--project SUBSTR`: Filter by parsed project/job ID or folder label
- `-f GROUP=LABEL` / `--filter GROUP=LABEL`: Repeatable structured taxonomy filter (e.g., `-f shot_type=talking_head_team -f condition=clean_or_after`)
- `--tag SUBSTR`: Substring match on flattened non-neutral tags
- `--has-speech`: Videos with non-empty spoken transcripts only
- `--min-duration SEC` / `--max-duration SEC`: Video duration bounds
- `--mode`: `hybrid` (default, SigLIP + FTS5 RRF fusion) | `visual` | `text`

---

## Custom Taxonomies

Built-in presets (`lvsi presets`):
- **`general`** *(default)* — `shot_type`, `setting`, `subject`
- **`local-services`** — `condition` (`dirty_or_before`, `clean_or_after`, `half_done_split`, `damaged_or_worn`), `shot_type`, `work_stage` + Before/After pairing config
- **`real-estate`** — `space`, `shot_type`, `lighting`
- **`none`** — Disables zero-shot tagging (keeps SigLIP visual + Whisper transcript search)

To define your own industry taxonomy (e.g., automotive detailing, landscaping, dental, restaurant), copy [examples/custom-taxonomy.example.json](examples/custom-taxonomy.example.json), edit the text prompts, and run:

```bash
lvsi retag --taxonomy my-taxonomy.json
```

Because `retag` operates directly on the stored float16 vectors in `.lvsi/embeddings.f16`, re-tagging 25,000+ photos takes only a few seconds.

---

## Using with AI Agents

See [AGENTS.md](AGENTS.md) for a concise prompt/reference you can drop into Claude Code, Codex, Antigravity, or Cursor so agents query the library with `--json` and inspect `--contact-sheet` grids before selecting clips or photos.

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest
```

The test suite runs in under 2 seconds without downloading model weights (using a deterministic stub vision engine to validate incremental sync, deduplication, deletions, compaction, hybrid search, retagging, contact sheets, and CLI commands).

## License

MIT — see [LICENSE](LICENSE).
