# AI Agent Guide — Local Visual Search Index (`lvsi`)

Use `lvsi` to discover photos and video clips from local media libraries without scanning folders manually. Always pass `--json` for machine-readable output and `--contact-sheet` when selecting visual assets.

## Core Agent Workflow

1. **Discover available tags & library size first:**
   ```bash
   lvsi stats
   lvsi presets --json
   ```
2. **Keep the index fresh (takes ~2–3s when unchanged):**
   ```bash
   lvsi sync --json
   ```
3. **Search with `--json` + `--contact-sheet`:**
   ```bash
   # Visual search for hero photos + contact sheet to visually verify picks
   lvsi search "dramatic before and after transformation in bright sunlight" \
     --type image --mode visual --limit 12 \
     --contact-sheet /tmp/lvsi_hits.jpg --json

   # Spoken video search (returns matching transcript segments & timestamps)
   lvsi search "warranty guarantee honest quote" \
     --type video --has-speech --orientation vertical --limit 10 --json

   # Structured taxonomy filter (repeatable -f group=label)
   lvsi search --type image -f condition=half_done_split --limit 12 \
     --contact-sheet /tmp/lvsi_splits.jpg --json
   ```
4. **Visually inspect `/tmp/lvsi_hits.jpg`** before choosing final `abs_path` values — never select hero photos blindly from similarity scores alone.
5. **Pull exact spoken timestamps before cutting videos:**
   ```bash
   lvsi info <media_id>
   ```
   Use the returned `segments` (`start_sec`, `end_sec`, `text`) and `rotation` / `width` / `height` to build exact `ffmpeg` cuts.
6. **Surface Before & After pairs across project folders:**
   ```bash
   lvsi before-after --limit 10 --json
   ```

## Notes for Agents
- Point to a specific workspace index via `--index-dir /path/to/.lvsi` or `LVSI_INDEX_DIR=/path/to/.lvsi`.
- Use `--mode visual` for purely descriptive visual queries (composition, colors, lighting) and `--mode text` for exact spoken words, folder names, or project IDs.
- Use `--mode hybrid` (default) when combining visual intent with spoken keywords or project metadata.
