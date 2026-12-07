"""Local SigLIP visual embedder and configurable zero-shot auto-tagger."""
from __future__ import annotations

from typing import Any

import numpy as np
import open_clip
import pillow_heif
import torch
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()


def select_device(preferred: str = "auto") -> torch.device:
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class VisionEngine:
    """Local open_clip (SigLIP/CLIP) encoder with pluggable zero-shot tag groups."""

    def __init__(
        self,
        model_name: str = "ViT-B-16-SigLIP",
        pretrained: str = "webli",
        taxonomy: dict[str, Any] | None = None,
        device: str = "auto",
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.taxonomy = taxonomy or {"groups": {}, "neutral_labels": []}
        self.device = select_device(device)

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Infer exact output embedding dimension from a tiny dummy text probe
        probe = self.encode_texts(["probe"])
        self.embed_dim = int(probe.shape[1])

        self._neutral_labels: set[str] = set(self.taxonomy.get("neutral_labels") or [])
        self._tag_names: list[tuple[str, str]] = []
        self._tag_matrix: np.ndarray | None = None
        self._init_tag_embeddings()

    def _init_tag_embeddings(self) -> None:
        groups: dict[str, dict[str, str]] = self.taxonomy.get("groups") or {}
        prompts: list[str] = []
        names: list[tuple[str, str]] = []
        for group, mapping in groups.items():
            for label, prompt in mapping.items():
                names.append((group, label))
                prompts.append(prompt)
        self._tag_names = names
        if prompts:
            self._tag_matrix = self.encode_texts(prompts)  # (T, D) normalized float32
        else:
            self._tag_matrix = None

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        feats = self.model.encode_image(tensors)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.detach().cpu().numpy().astype(np.float32)

    def auto_tag(self, vecs: np.ndarray) -> list[dict[str, Any]]:
        """Compute zero-shot taxonomy tags for a batch of (N, D) L2-normalized embeddings."""
        n = len(vecs)
        if n == 0:
            return []
        if self._tag_matrix is None or not self._tag_names:
            return [{"best": {}, "scores": {}, "tags_text": ""} for _ in range(n)]

        sims = vecs.astype(np.float32) @ self._tag_matrix.T
        group_slices: dict[str, list[tuple[int, str]]] = {}
        for idx, (group, label) in enumerate(self._tag_names):
            group_slices.setdefault(group, []).append((idx, label))

        results: list[dict[str, Any]] = []
        for row in sims:
            best: dict[str, str] = {}
            scores: dict[str, dict[str, float]] = {}
            tags_list: list[str] = []

            for group, items in group_slices.items():
                g_scores = {label: float(row[idx]) for idx, label in items}
                top_label, top_val = max(g_scores.items(), key=lambda kv: kv[1])
                best[group] = top_label
                scores[group] = {k: round(v, 4) for k, v in g_scores.items()}

                if top_label not in self._neutral_labels:
                    tags_list.append(top_label)
                # Surface strong secondary signals close to the top score
                for lbl, val in g_scores.items():
                    if lbl != top_label and val >= top_val - 0.015 and val >= 0.08:
                        if lbl not in self._neutral_labels:
                            tags_list.append(lbl)

            results.append(
                {
                    "best": best,
                    "scores": scores,
                    "tags_text": " ".join(dict.fromkeys(tags_list)),
                }
            )
        return results


def load_image_rgb(path: str, max_side: int = 512) -> tuple[Image.Image, int, int, str]:
    """Open JPG/PNG/WEBP/HEIC/AVIF cleanly, apply EXIF rotation, return (RGB PIL, w, h, captured_at)."""
    captured_at = ""
    with Image.open(path) as im:
        try:
            exif = im.getexif()
            if exif:
                # 36867 = DateTimeOriginal, 306 = DateTime
                captured_at = str(exif.get(36867) or exif.get(306) or "")
        except Exception:
            pass
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        if max(w, h) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        rgb = im.convert("RGB")
    return rgb, w, h, captured_at
