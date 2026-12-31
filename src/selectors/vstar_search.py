"""V*-inspired Guided Visual Search + Visual Working Memory (VWM) region selector.

Adapts the core cognitive search architecture of V* (Wu & Xie, CVPR 2024;
SEAL / visual_search.py) to CropREC's frozen-VLM, tight-budget Referring Expression
Comprehension setting:
  1. Linguistic Cue Decomposition: splits a referring expression into
     (target_phrase, landmark_phrases, spatial_relation) with zero extra VLM calls.
  2. Visual A* Priority-Queue Tree Search: recursively expands the highest-priority
     spatial region using aspect-adaptive 4-way subdivision, depth-fair ancestor
     density accumulation, per-window z-score prominence & early stopping, global
     Level-1 landmark grounding, unstretched global Stage-1 gist prior, and
     matched-scale visual-evidence verification gating.
  3. Visual Working Memory (VWM): records full intermediate search & gating
     diagnostics (for offline error analysis and threshold sweeps) and assembles
     area-controlled, budget-compliant CropProposal(s).

Never accesses ground-truth annotations (gt_bbox, area_ratio, slice, etc.).
"""

from __future__ import annotations

import functools
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import PriorityQueue
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.pipeline.geometry import area, iou, sanitize_crop_box, union
from src.selectors.base import (
    BaseRegionSelector,
    CropProposal,
    SelectorInput,
    register_selector,
)

# ---------------------------------------------------------------------------
# 1. Lightweight Expression Cue Decomposition (Zero VLM tokens)
# ---------------------------------------------------------------------------

_BINARY_RELATIONS: list[tuple[str, str]] = [
    (r"\bto the left of\b", "left"),
    (r"\bon the left of\b", "left"),
    (r"\bto the right of\b", "right"),
    (r"\bon the right of\b", "right"),
    (r"\bin front of\b", "front"),
    (r"\bin back of\b", "back"),
    (r"\bon top of\b", "above"),
    (r"\bnext to\b", "near"),
    (r"\bclose to\b", "near"),
    (r"\bnear to\b", "near"),
    (r"\bleft of\b", "left"),
    (r"\bright of\b", "right"),
    (r"\bbetween\b", "between"),
    (r"\bbeside\b", "near"),
    (r"\bnear\b", "near"),
    (r"\babove\b", "above"),
    (r"\bover\b", "above"),
    (r"\bbelow\b", "below"),
    (r"\bunderneath\b", "below"),
    (r"\bunder\b", "below"),
    (r"\bbehind\b", "back"),
]

_UNARY_RELATIONS: list[tuple[str, str]] = [
    (r"\b(?:on the |at the )?(?:far )?left(?:most| side)?\b", "left"),
    (r"\b(?:on the |at the )?(?:far )?right(?:most| side)?\b", "right"),
    (r"\b(?:on the |at the )?top(?:most)?\b", "above"),
    (r"\b(?:on the |at the )?bottom(?:most)?\b", "below"),
    (r"\b(?:in the )?(?:middle|center|centre)\b", "center"),
    (r"\b(?:in the |at the )?(?:front(?:most)?|closest|nearest)\b", "front"),
    (r"\b(?:in the |at the )?(?:back(?:most)?|farthest|furthest)\b", "back"),
]

_ORDINAL_PATTERN = re.compile(
    r"\b(?:second|third|fourth|fifth|2nd|3rd|4th|5th)\b", re.IGNORECASE
)

_LEADING_POLITE = re.compile(
    r"^(?:(?:could|would|can|will)\s+you\s+(?:please\s+)?|"
    r"please\s+|"
    r"i\s+(?:would\s+like|want|need|hope|wish)\s+(?:to\s+)?|"
    r"(?:give|get|hand|bring|pass)\s+me\s+|"
    r"(?:pick\s+up|reach\s+for|point\s+to|pick|grab|grasp|take|get|pass|find|locate|select|fetch|bring)\s+|"
    r"(?:the|a|an)\s+)",
    re.IGNORECASE,
)

_TRAILING_CLAUSES = re.compile(
    r"\s+\b(?:that is|which is|that's|who is|located|positioned|sitting|lying|standing|from|on|in|at)\s*$",
    re.IGNORECASE,
)

_NON_OBJECT_LANDMARKS = frozenset(
    {
        "left",
        "right",
        "top",
        "bottom",
        "center",
        "centre",
        "middle",
        "front",
        "back",
        "edge",
        "left edge",
        "right edge",
        "top edge",
        "bottom edge",
        "left side",
        "right side",
        "corner",
        "left corner",
        "right corner",
        "image",
        "picture",
        "table",
        "scene",
    }
)

_TRAILING_PUNCT = re.compile(r"[\s.,!?;:]+$")


@dataclass(frozen=True)
class SearchCues:
    full_expr: str
    target_phrase: str
    landmark_phrase: str | None
    landmark_phrases: tuple[str, ...] = ()
    relation: str | None = None  # left|right|above|below|front|back|near|center|between|None
    is_binary_relation: bool = False
    is_ordinal: bool = False


def _clean_phrase(text: str) -> str:
    text = _TRAILING_PUNCT.sub("", text.strip())
    # Iteratively peel nested conversational wrappers ("would you please" + "bring me" + "the")
    for _ in range(6):
        updated = _LEADING_POLITE.sub("", text).strip()
        if updated == text:
            break
        text = updated
    text = re.sub(r"^(?:which is|that is|located|positioned|sitting|lying)\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.I)
    for _ in range(3):
        updated = _TRAILING_CLAUSES.sub("", text).strip()
        if updated == text:
            break
        text = updated
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _valid_landmark(phrase: str) -> bool:
    return bool(phrase) and phrase.lower() not in _NON_OBJECT_LANDMARKS


def decompose_expression(expression: str, enable: bool = True) -> SearchCues:
    """Decompose a referring expression into target cue, landmark cue(s), and spatial relation.

    When enable=False, preserves raw expression verbatim as target_phrase (pure no-decomp ablation).
    """
    raw = re.sub(r"\s+", " ", expression.strip())
    if not raw or not enable:
        return SearchCues(raw, raw, None, (), None, False, False)

    is_ordinal = bool(_ORDINAL_PATTERN.search(raw))

    # 1. Binary spatial relations ("<target> <rel> <landmark>" or "<target> between <A> and <B>")
    for pattern, rel_type in _BINARY_RELATIONS:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if not match:
            continue
        left_part = _clean_phrase(raw[: match.start()])
        right_raw = raw[match.end() :]
        if rel_type == "between":
            parts = re.split(r"\band\b", right_raw, maxsplit=1, flags=re.IGNORECASE)
            lms = tuple(p for p in (_clean_phrase(x) for x in parts) if _valid_landmark(p))
            if left_part and lms:
                return SearchCues(raw, left_part, lms[0], lms, "between", True, is_ordinal)
        right_part = _clean_phrase(right_raw)
        if left_part and _valid_landmark(right_part):
            return SearchCues(raw, left_part, right_part, (right_part,), rel_type, True, is_ordinal)
        if left_part:
            unary_hint = None
            for upat, urel in _UNARY_RELATIONS:
                if re.search(upat, right_raw, flags=re.IGNORECASE):
                    unary_hint = urel
                    break
            return SearchCues(raw, left_part, None, (), unary_hint, False, is_ordinal)

    # 2. Unary global spatial cues (skip extreme-edge unary bias for ordinals like "second from left")
    if not is_ordinal:
        for pattern, rel_type in _UNARY_RELATIONS:
            match = re.search(pattern, raw, flags=re.IGNORECASE)
            if match:
                without_rel = (raw[: match.start()] + " " + raw[match.end() :]).strip()
                target = _clean_phrase(without_rel) or _clean_phrase(raw) or raw
                return SearchCues(raw, target, None, (), rel_type, False, False)

    cleaned = _clean_phrase(raw) or raw
    return SearchCues(raw, cleaned, None, (), None, False, is_ordinal)


# ---------------------------------------------------------------------------
# 2. Lightweight Frozen Vision-Language Cue Scorer (SigLIP / CLIP)
# ---------------------------------------------------------------------------

class CueScorerProtocol(Protocol):
    def score_views(self, views: list[Image.Image], texts: list[str]) -> np.ndarray:
        """Return calibrated [0, 1] similarity/presence scores of shape (len(views), len(texts))."""
        ...

    def metadata(self) -> dict[str, Any]:
        ...


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    if not isinstance(out, torch.Tensor):
        out = out.pooler_output
    return F.normalize(out.float(), dim=-1)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SigLIPCueScorer:
    """Frozen SigLIP/CLIP scorer with calibrated presence probabilities and text caching."""

    def __init__(
        self,
        model_id_or_path: str = "google/siglip-base-patch16-224",
        revision: str | None = None,
        local_dir: str | None = "data/siglip",
        device: str = "auto",
        dtype: str = "auto",
    ):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        has_local = bool(local_dir) and (Path(local_dir) / "config.json").exists()
        path = str(local_dir) if has_local else model_id_or_path
        opts = {"revision": revision} if (revision and not has_local) else {}
        self.device = resolve_device(device)
        if dtype == "auto":
            if self.device.type == "cuda":
                self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = getattr(torch, dtype)
        self.model_source = path
        self.model = AutoModel.from_pretrained(path, dtype=self.dtype, **opts).eval()
        self.model.requires_grad_(False).to(self.device)
        cfg = self.model.config
        if cfg.model_type not in {"siglip", "clip"}:
            raise ValueError(f"Expected SigLIP or CLIP scorer, got {cfg.model_type}")
        self.is_siglip = cfg.model_type == "siglip"
        self.max_length = cfg.text_config.max_position_embeddings
        self.tokenizer = AutoTokenizer.from_pretrained(path, **opts)
        self.processor = AutoImageProcessor.from_pretrained(path, **opts)
        self._text_cache: dict[str, torch.Tensor] = {}
        self._param_count = sum(p.numel() for p in self.model.parameters())

    def metadata(self) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "model_type": "siglip" if self.is_siglip else "clip",
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "num_parameters": self._param_count,
        }

    @torch.inference_mode()
    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            tokens = self.tokenizer(
                missing,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            kwargs: dict[str, Any] = {"input_ids": tokens["input_ids"].to(self.device)}
            if not self.is_siglip and "attention_mask" in tokens:
                kwargs["attention_mask"] = tokens["attention_mask"].to(self.device)
            feats = _extract_feature_tensor(self.model.get_text_features(**kwargs))
            for text, vec in zip(missing, feats, strict=True):
                self._text_cache[text] = vec
        return torch.stack([self._text_cache[t] for t in texts], dim=0)

    @torch.inference_mode()
    def score_views(self, views: list[Image.Image], texts: list[str]) -> np.ndarray:
        if not views or not texts:
            return np.zeros((len(views), len(texts)), dtype=np.float32)
        text_feats = self._encode_texts(texts)
        pixels = self.processor(images=views, return_tensors="pt")["pixel_values"].to(
            device=self.device, dtype=self.dtype
        )
        img_feats = _extract_feature_tensor(self.model.get_image_features(pixel_values=pixels))
        cosine = img_feats @ text_feats.T  # float32 (V, T)

        if self.is_siglip and hasattr(self.model, "logit_scale") and hasattr(self.model, "logit_bias"):
            scale = self.model.logit_scale.exp().float()
            bias = self.model.logit_bias.float()
            probs = torch.sigmoid(cosine * scale + bias)
            scores = 0.7 * probs + 0.3 * torch.clamp((cosine + 1.0) * 0.5, 0.0, 1.0)
        else:
            scores = torch.clamp((cosine + 1.0) * 0.5, 0.0, 1.0)
        return scores.detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Spatial Heatmap, Global Relation Fields & Visual A* Tree Search Utilities
# ---------------------------------------------------------------------------

@functools.total_ordering
class _Prioritize:
    """Priority-queue wrapper (mirrors penghao-wu/vstar visual_search.py)."""

    def __init__(self, priority: float, tie_breaker: int, item: dict[str, Any]):
        self.priority = priority
        self.tie_breaker = tie_breaker
        self.item = item

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Prioritize):
            return NotImplemented
        return (self.priority, self.tie_breaker) == (other.priority, other.tie_breaker)

    def __lt__(self, other: _Prioritize) -> bool:
        return (self.priority, self.tie_breaker) < (other.priority, other.tie_breaker)


def _zscores(values: np.ndarray) -> np.ndarray:
    """Per-element z-score vector: (x - mean) / std; returns zeros if values are flat."""
    arr = values.astype(np.float32).ravel()
    if arr.size < 2:
        return np.zeros_like(arr, dtype=np.float32)
    std = float(arr.std())
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - float(arr.mean())) / std).astype(np.float32)


def _zscore_peak(values: np.ndarray) -> float:
    zs = _zscores(values)
    return float(zs.max()) if zs.size else 0.0


def split_4subpatches(bbox: list[int], overlap: float = 0.12) -> list[list[int]]:
    """Aspect-ratio adaptive 4-way subdivision (adapted from V* split_4subpatches)."""
    x1, y1, x2, y2 = bbox
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    hw_ratio = h / w
    if hw_ratio >= 2.0:
        nx, ny = 1, 4
    elif hw_ratio <= 0.5:
        nx, ny = 4, 1
    else:
        nx, ny = 2, 2

    pad_x = int(round(w * overlap / max(1, nx))) if nx > 1 else 0
    pad_y = int(round(h * overlap / max(1, ny))) if ny > 1 else 0
    step_x = w / nx
    step_y = h / ny

    children: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            cx1 = max(x1, int(math.floor(x1 + i * step_x)) - pad_x)
            cy1 = max(y1, int(math.floor(y1 + j * step_y)) - pad_y)
            cx2 = min(x2, int(math.ceil(x1 + (i + 1) * step_x)) + pad_x)
            cy2 = min(y2, int(math.ceil(y1 + (j + 1) * step_y)) + pad_y)
            if cx2 > cx1 and cy2 > cy1:
                children.append([cx1, cy1, cx2, cy2])
    return children


def _overlapping_grid(bbox: list[int], grid_n: int, window_ratio: float) -> list[list[int]]:
    """Generate grid_n x grid_n overlapping inspection windows inside bbox."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    win_w = min(w, max(16, int(round(w * window_ratio))))
    win_h = min(h, max(16, int(round(h * window_ratio))))

    xs = (
        [x1]
        if grid_n <= 1 or w <= win_w
        else [int(round(x1 + i * (w - win_w) / (grid_n - 1))) for i in range(grid_n)]
    )
    ys = (
        [y1]
        if grid_n <= 1 or h <= win_h
        else [int(round(y1 + j * (h - win_h) / (grid_n - 1))) for j in range(grid_n)]
    )
    return [[wx, wy, min(x2, wx + win_w), min(y2, wy + win_h)] for wy in ys for wx in xs]


def _centered_box(cx: float, cy: float, bw: int, bh: int, image_size: tuple[int, int]) -> list[int]:
    """Construct an exact (bw x bh) integer box centered at (cx, cy), clamped inside image_size."""
    w, h = image_size
    bw = max(16, min(w, int(bw)))
    bh = max(16, min(h, int(bh)))
    x1 = max(0, min(w - bw, int(round(cx - bw / 2.0))))
    y1 = max(0, min(h - bh, int(round(cy - bh / 2.0))))
    return [x1, y1, x1 + bw, y1 + bh]


def _normalize_map(hmap: np.ndarray) -> np.ndarray:
    lo, hi = float(hmap.min()), float(hmap.max())
    if hi - lo > 1e-8:
        return ((hmap - lo) / (hi - lo)).astype(np.float32)
    return np.zeros_like(hmap, dtype=np.float32)


def _node_mesh(node_bbox: list[int], image_size: tuple[int, int], res: int) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized full-image (gx, gy) coordinates in [0, 1] for each cell of node_bbox."""
    nx1, ny1, nx2, ny2 = node_bbox
    img_w, img_h = float(image_size[0]), float(image_size[1])
    xs = np.linspace(nx1 + (nx2 - nx1) / (2 * res), nx2 - (nx2 - nx1) / (2 * res), res) / img_w
    ys = np.linspace(ny1 + (ny2 - ny1) / (2 * res), ny2 - (ny2 - ny1) / (2 * res), res) / img_h
    gx, gy = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    return gx, gy


def _splat_window_scores(
    node_bbox: list[int],
    windows: list[list[int]],
    scores: np.ndarray,
    res: int,
) -> np.ndarray:
    """Project sub-window scores onto a (res, res) heatmap in node coordinates."""
    nx1, ny1, nx2, ny2 = node_bbox
    nw, nh = max(1.0, float(nx2 - nx1)), max(1.0, float(ny2 - ny1))
    acc = np.zeros((res, res), dtype=np.float32)
    cnt = np.zeros((res, res), dtype=np.float32)
    for win, sc in zip(windows, scores, strict=True):
        ix1 = max(0, min(res - 1, int(math.floor((win[0] - nx1) / nw * res))))
        iy1 = max(0, min(res - 1, int(math.floor((win[1] - ny1) / nh * res))))
        ix2 = max(ix1 + 1, min(res, int(math.ceil((win[2] - nx1) / nw * res))))
        iy2 = max(iy1 + 1, min(res, int(math.ceil((win[3] - ny1) / nh * res))))
        acc[iy1:iy2, ix1:ix2] += float(sc)
        cnt[iy1:iy2, ix1:ix2] += 1.0
    valid = cnt > 0
    out = np.zeros((res, res), dtype=np.float32)
    out[valid] = acc[valid] / cnt[valid]
    return out


def _box_prior_map(
    node_bbox: list[int],
    boxes: list[list[float]],
    image_size: tuple[int, int],
    res: int,
    sigma: float,
) -> np.ndarray:
    """Global-scale soft Gaussian spatial prior centered on Stage-1 gist boxes (never re-stretched)."""
    if not boxes:
        return np.zeros((res, res), dtype=np.float32)
    img_w, img_h = float(image_size[0]), float(image_size[1])
    gx, gy = _node_mesh(node_bbox, image_size, res)
    prior = np.zeros((res, res), dtype=np.float32)
    for rank, box in enumerate(boxes):
        cx = 0.5 * (box[0] + box[2]) / img_w
        cy = 0.5 * (box[1] + box[3]) / img_h
        bw = max(sigma, (box[2] - box[0]) / img_w)
        bh = max(sigma, (box[3] - box[1]) / img_h)
        weight = 1.0 / (1.0 + 0.5 * rank)
        gauss = np.exp(-0.5 * (((gx - cx) / bw) ** 2 + ((gy - cy) / bh) ** 2))
        prior = np.maximum(prior, (weight * gauss).astype(np.float32))
    return np.clip(prior, 0.0, 1.0)


def _unary_relation_field(
    node_bbox: list[int],
    image_size: tuple[int, int],
    relation: str,
    res: int,
    sharpness: float,
) -> np.ndarray:
    """Global-scale spatial preference map for unary relations (never re-stretched per child)."""
    gx, gy = _node_mesh(node_bbox, image_size, res)
    if relation == "left":
        raw = 1.0 - gx
    elif relation == "right":
        raw = gx
    elif relation in {"above", "back"}:
        raw = 1.0 - gy
    elif relation in {"below", "front"}:
        raw = gy
    elif relation == "center":
        raw = np.exp(-sharpness * ((gx - 0.5) ** 2 + (gy - 0.5) ** 2))
    else:
        return np.zeros((res, res), dtype=np.float32)
    return np.power(np.clip(raw, 0.0, 1.0), max(1.0, sharpness * 0.6)).astype(np.float32)


def _relational_field_from_landmarks(
    node_bbox: list[int],
    image_size: tuple[int, int],
    landmark_points: list[tuple[float, float]],
    relation: str,
    res: int,
    sharpness: float,
) -> np.ndarray:
    """Project global normalized landmark point(s) into node_bbox via spatial relation."""
    if not landmark_points:
        return np.zeros((res, res), dtype=np.float32)
    gx, gy = _node_mesh(node_bbox, image_size, res)

    if relation == "between" and len(landmark_points) >= 2:
        (ax, ay), (bx, by) = landmark_points[0], landmark_points[1]
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        span = max(0.14, 0.45 * math.hypot(bx - ax, by - ay))
        return np.exp(-0.5 * (((gx - mx) ** 2 + (gy - my) ** 2) / (span**2))).astype(np.float32)

    lx, ly = landmark_points[0]
    dx = gx - lx
    dy = gy - ly
    dist = np.hypot(dx, dy) + 1e-6
    prox = np.exp(-0.5 * (dist / 0.45) ** 2)

    if relation == "left":
        direction = 1.0 / (1.0 + np.exp(sharpness * (dx + 0.04) * 4.0))
        align = np.exp(-0.5 * (dy / 0.30) ** 2)
        field_map = prox * direction * align
    elif relation == "right":
        direction = 1.0 / (1.0 + np.exp(-sharpness * (dx - 0.04) * 4.0))
        align = np.exp(-0.5 * (dy / 0.30) ** 2)
        field_map = prox * direction * align
    elif relation in {"above", "back"}:
        direction = 1.0 / (1.0 + np.exp(sharpness * (dy + 0.04) * 4.0))
        align = np.exp(-0.5 * (dx / 0.30) ** 2)
        field_map = prox * direction * align
    elif relation in {"below", "front"}:
        direction = 1.0 / (1.0 + np.exp(-sharpness * (dy - 0.04) * 4.0))
        align = np.exp(-0.5 * (dx / 0.30) ** 2)
        field_map = prox * direction * align
    elif relation == "near":
        field_map = np.exp(-0.5 * ((dist - 0.16) / 0.24) ** 2)
    else:
        field_map = prox
    return np.clip(field_map, 0.0, 1.0).astype(np.float32)


def _subpatch_heatmap_mean(
    parent_map: np.ndarray,
    parent_bbox: list[int],
    sub_bbox: list[int],
) -> float:
    """Area-invariant mean heatmap density inside sub_bbox (in [0, 1])."""
    res = parent_map.shape[0]
    px1, py1, px2, py2 = parent_bbox
    pw, ph = max(1.0, float(px2 - px1)), max(1.0, float(py2 - py1))
    ix1 = max(0, min(res - 1, int(math.floor((sub_bbox[0] - px1) / pw * res))))
    iy1 = max(0, min(res - 1, int(math.floor((sub_bbox[1] - py1) / ph * res))))
    ix2 = max(ix1 + 1, min(res, int(math.ceil((sub_bbox[2] - px1) / pw * res))))
    iy2 = max(iy1 + 1, min(res, int(math.ceil((sub_bbox[3] - py1) / ph * res))))
    return float(parent_map[iy1:iy2, ix1:ix2].mean())


def _fit_enclosing_box(
    tight_box: list[int],
    context_box: list[int],
    image_size: tuple[int, int],
    minimum: int,
    max_area_ratio: float,
) -> list[int]:
    """Return a box strictly containing tight_box while staying within max_area_ratio."""
    w, h = image_size
    tx1, ty1, tx2, ty2 = tight_box
    tw, th = tx2 - tx1, ty2 - ty1
    enclosing = sanitize_crop_box(union([tight_box, context_box]), image_size, scale=1.0, minimum=minimum)
    cap = w * h * max_area_ratio
    cur_area = area(enclosing)
    if cur_area <= cap:
        return enclosing
    ew, eh = enclosing[2] - enclosing[0], enclosing[3] - enclosing[1]
    scale = math.sqrt(cap / max(1.0, float(cur_area)))
    nw = min(w, max(tw, minimum, int(math.floor(ew * scale))))
    nh = min(h, max(th, minimum, int(math.floor(eh * scale))))
    # If clamping one side to tw/th pushed nw*nh slightly over cap, trim the non-clamped axis
    if nw * nh > cap:
        if nh > th and nw > 0:
            nh = max(th, min(nh, int(math.floor(cap / nw))))
        if nw * nh > cap and nw > tw and nh > 0:
            nw = max(tw, min(nw, int(math.floor(cap / nh))))
    # Position [x1, x1+nw] to strictly contain [tx1, tx2] while staying closest to enclosing center
    ecx = 0.5 * (enclosing[0] + enclosing[2])
    ecy = 0.5 * (enclosing[1] + enclosing[3])
    lo_x, hi_x = max(0, tx2 - nw), min(tx1, w - nw)
    lo_y, hi_y = max(0, ty2 - nh), min(ty1, h - nh)
    x1 = max(lo_x, min(hi_x, int(round(ecx - nw / 2.0))))
    y1 = max(lo_y, min(hi_y, int(round(ecy - nh / 2.0))))
    return [x1, y1, x1 + nw, y1 + nh]


def _expand_to_min_area(
    box: list[int],
    image_size: tuple[int, int],
    minimum: int,
    min_area_ratio: float,
) -> list[int]:
    """Ensure a search crop is not clipped down to a tiny postage stamp (< min_area_ratio)."""
    w, h = image_size
    cur_area = area(box)
    floor_area = w * h * min_area_ratio
    if cur_area >= floor_area or floor_area <= 0 or cur_area <= 0:
        return sanitize_crop_box(box, image_size, scale=1.0, minimum=minimum)
    grow = math.sqrt(floor_area / cur_area)
    return sanitize_crop_box(box, image_size, scale=grow, minimum=minimum)


def _shrink_to_max_area(
    box: list[int],
    image_size: tuple[int, int],
    minimum: int,
    max_area_ratio: float,
) -> list[int]:
    """Ensure box does not exceed max_area_ratio of the image while staying centered & >= minimum."""
    w, h = image_size
    cur_area = area(box)
    cap = w * h * max_area_ratio
    if cur_area <= cap or cap <= 0:
        return sanitize_crop_box(box, image_size, scale=1.0, minimum=minimum)
    shrink = math.sqrt(cap / cur_area)
    return sanitize_crop_box(box, image_size, scale=shrink, minimum=minimum)


def _asymmetric_context_expand(
    target_box: list[int],
    landmark_box: list[int],
    image_size: tuple[int, int],
    minimum: int,
    max_area_ratio: float,
) -> list[int]:
    """Expand target_box asymmetrically toward landmark_box while strictly enforcing max_area_ratio."""
    tx1, ty1, tx2, ty2 = target_box
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
    lcx, lcy = 0.5 * (landmark_box[0] + landmark_box[2]), 0.5 * (landmark_box[1] + landmark_box[3])
    tw, th = max(minimum, tx2 - tx1), max(minimum, ty2 - ty1)

    nx1 = tx1 - max(0.0, tcx - lcx) * 0.50 - tw * 0.15
    nx2 = tx2 + max(0.0, lcx - tcx) * 0.50 + tw * 0.15
    ny1 = ty1 - max(0.0, tcy - lcy) * 0.50 - th * 0.15
    ny2 = ty2 + max(0.0, lcy - tcy) * 0.50 + th * 0.15
    cand = sanitize_crop_box([nx1, ny1, nx2, ny2], image_size, scale=1.0, minimum=minimum)
    return _shrink_to_max_area(cand, image_size, minimum, max_area_ratio)


# ---------------------------------------------------------------------------
# 4. Visual Working Memory (VWM) & VStarLiteSelector
# ---------------------------------------------------------------------------

@dataclass
class VisualWorkingMemory:
    cues: SearchCues
    # Final post-gate selected target box & score
    target_box: list[int]
    target_score: float
    # Pre-gate Visual A* best discovered region & detailed scores (for offline diagnosis)
    best_search_box: list[int]
    best_search_score: float
    semantic_score: float
    context_bonus: float
    peak_z: float
    # Stage-1 matched-scale verification telemetry
    stage1_eval_score: float | None
    stage1_matched_sem: float | None
    search_matched_sem: float | None
    score_margin: float | None
    matched_sem_margin: float | None
    kept_stage1: bool
    jumped_from_stage1: bool
    # Landmark & search termination telemetry
    landmark_box: list[int] | None
    landmark_score: float
    landmark_z: float
    search_steps: int
    early_stop_reason: str
    used_context_fallback: bool
    last_margin: float = 0.0
    search_confidence: float = 0.0
    escalated: bool = False
    fusion_used: bool = False
    stage1_box: list[int] | None = None
    siglip_views: int = 0
    search_path_boxes: list[list[int]] = field(default_factory=list)
    step_traces: list[dict[str, Any]] = field(default_factory=list)
    search_ms: float = 0.0


class VStarLiteSelector(BaseRegionSelector):
    """Lightweight V*-inspired Guided Visual Search + Visual Working Memory region selector."""

    def __init__(
        self,
        cfg: dict[str, Any],
        vstar_cfg: dict[str, Any] | None = None,
        scorer: CueScorerProtocol | None = None,
        name: str = "vstar_gist_single",
    ):
        self.cfg = cfg
        self.vcfg = dict(vstar_cfg or {})
        self.name = name
        self._scorer = scorer
        self.last_vwm: VisualWorkingMemory | None = None

    @property
    def scorer(self) -> CueScorerProtocol:
        if self._scorer is None:
            self._scorer = SigLIPCueScorer(
                model_id_or_path=self.vcfg.get("scorer_model_id", "google/siglip-base-patch16-224"),
                revision=self.vcfg.get("scorer_revision"),
                local_dir=self.vcfg.get("scorer_local_dir", "data/siglip"),
                device=self.vcfg.get("scorer_device", "auto"),
                dtype=self.vcfg.get("scorer_dtype", "auto"),
            )
        return self._scorer

    def _load_image(self, inp: SelectorInput) -> Image.Image:
        extra = inp.extra or {}
        if "image" in extra and isinstance(extra["image"], Image.Image):
            return extra["image"].convert("RGB")
        if "image_path" not in extra:
            raise ValueError("VStarLiteSelector requires inp.extra['image_path'] or ['image']")
        with Image.open(extra["image_path"]) as im:
            return im.convert("RGB")

    def search(self, image: Image.Image, inp: SelectorInput) -> VisualWorkingMemory:
        """Run Visual A* priority-queue search + matched-scale verification and populate VWM."""
        t0 = time.perf_counter()
        v = self.vcfg
        w, h = image.size
        img_area = float(w * h)
        use_decomp = bool(v.get("use_phrase_decomposition", True))
        cues = decompose_expression(inp.expression, enable=use_decomp)

        text_queries = [cues.full_expr]
        if cues.target_phrase not in text_queries:
            text_queries.append(cues.target_phrase)
        target_idx = text_queries.index(cues.target_phrase)
        landmark_indices: list[int] = []
        for lm in cues.landmark_phrases:
            if lm not in text_queries:
                text_queries.append(lm)
            landmark_indices.append(text_queries.index(lm))

        prior_w = float(v.get("stage1_prior_weight", 0.30))
        vwm_mode = str(v.get("vwm_mode", "single"))
        is_fusion = vwm_mode == "fusion"
        is_selective = vwm_mode == "selective"
        is_cascade = vwm_mode == "cascade"
        stage1_failed = bool(((inp.extra or {}).get("stage1") or {}).get("parse_failed"))
        raw_stage1_boxes = (
            []
            if stage1_failed
            else [c["bbox"] for c in inp.candidates if c.get("bbox")]
        )
        raw_stage1_boxes = [b for b in raw_stage1_boxes if 0 < area(b) < 0.92 * img_area]
        # In fusion/cascade mode, Stage 1 does NOT bias the search tree (stage1_prior_weight == 0.0),
        # and in cascade mode it is only consulted when search_confidence < confidence_threshold.
        stage1_boxes = raw_stage1_boxes if prior_w > 0.0 else []
        s1_candidate = raw_stage1_boxes[0] if raw_stage1_boxes else None

        grid_n = int(v.get("grid_size", 3))
        win_ratio = float(v.get("window_ratio", 0.45))
        res = int(v.get("heatmap_res", 24))
        overlap = float(v.get("subpatch_overlap", 0.12))
        smallest_size = int(v.get("smallest_size", 140))
        max_steps = int(v.get("max_steps", 4))
        prom_z_base = float(v.get("target_prominence_z", 1.15))
        prom_z_decay = float(v.get("target_prominence_decay", 0.85))
        lm_prom_z = float(v.get("landmark_prominence_z", 1.00))
        early_stop_z = float(v.get("early_stop_z", 1.85))
        early_stop_min = float(v.get("early_stop_min_score", 0.22))
        max_stop_ratio = float(v.get("max_stop_area_ratio", 0.15))
        sharpness = float(v.get("relation_sharpness", 2.5))
        prior_sigma = float(v.get("stage1_prior_sigma", 0.20))
        verify_margin = float(v.get("stage1_verify_margin", 0.03))
        min_rescue_z = float(v.get("stage1_min_rescue_z", 1.00))

        w_target = float(v.get("target_weight", 0.55))
        w_full = float(v.get("full_expr_weight", 0.25))
        w_ctx = float(v.get("context_weight", 0.20))
        w_ctx_fallback = float(v.get("context_fallback_weight", 0.65))

        root = {"bbox": [0, 0, w, h], "scale_level": 1, "score": 1.0, "parent_index": -1}
        queue: PriorityQueue[_Prioritize] = PriorityQueue()
        tie = 0
        queue.put(_Prioritize(-1.0, tie, root))
        search_path: list[dict[str, Any]] = []
        step_traces: list[dict[str, Any]] = []

        best_search_box = [0, 0, w, h]
        best_search_score = -1.0
        best_search_sem = -1.0
        best_search_ctx_bonus = 0.0
        best_search_z = 0.0
        last_margin = 0.0

        stage1_eval_box: list[int] | None = None
        stage1_eval_score: float | None = None

        global_landmark_points: list[tuple[float, float]] = []
        best_landmark_box: list[int] | None = None
        best_landmark_score = -1.0
        best_landmark_z = 0.0
        used_context_fallback = False
        siglip_views = 0
        early_stop_reason = "max_steps"

        while not queue.empty() and len(search_path) < max_steps:
            node = queue.get().item
            node_idx = len(search_path)
            search_path.append(node)
            nb = node["bbox"]
            level = node["scale_level"]

            windows = _overlapping_grid(nb, grid_n, win_ratio)
            extra_windows: list[list[int]] = []
            if level == 1 and stage1_boxes:
                stage1_eval_box = sanitize_crop_box(stage1_boxes[0], (w, h), scale=1.5, minimum=64)
                extra_windows.append(stage1_eval_box)

            win_boxes = windows + extra_windows
            views = [image.crop(tuple(b)) for b in win_boxes]
            siglip_views += len(views)
            win_scores = self.scorer.score_views(views, text_queries)

            full_vec = win_scores[:, 0]
            target_vec = win_scores[:, target_idx]
            grid_len = len(windows)
            lm_first_vec = win_scores[:, landmark_indices[0]] if landmark_indices else None

            # Ground global landmark(s) at Level 1 using grid windows only
            if level == 1 and landmark_indices:
                for l_idx in landmark_indices:
                    lm_vec = win_scores[:grid_len, l_idx]
                    lz = _zscore_peak(lm_vec)
                    lm_best_i = int(np.argmax(lm_vec))
                    if lz > best_landmark_z:
                        best_landmark_z = lz
                    if lz >= lm_prom_z:
                        lm_box = windows[lm_best_i]
                        lx = 0.5 * (lm_box[0] + lm_box[2]) / w
                        ly = 0.5 * (lm_box[1] + lm_box[3]) / h
                        global_landmark_points.append((lx, ly))
                        if float(lm_vec[lm_best_i]) > best_landmark_score:
                            best_landmark_score = float(lm_vec[lm_best_i])
                            best_landmark_box = lm_box

            if (
                level == 1
                and not global_landmark_points
                and cues.is_binary_relation
                and inp.reference_objects
                and prior_w > 0.0
            ):
                ref_box = inp.reference_objects[0].get("bbox")
                if ref_box and area(ref_box) > 0:
                    best_landmark_box = [int(round(c)) for c in ref_box]
                    global_landmark_points.append(
                        (0.5 * (ref_box[0] + ref_box[2]) / w, 0.5 * (ref_box[1] + ref_box[3]) / h)
                    )

            target_map = _splat_window_scores(nb, win_boxes, target_vec, res)
            full_map = _splat_window_scores(nb, win_boxes, full_vec, res)

            if global_landmark_points and cues.relation:
                context_map = _relational_field_from_landmarks(
                    nb, (w, h), global_landmark_points, cues.relation, res, sharpness
                )
            elif cues.relation and not cues.is_binary_relation:
                context_map = _unary_relation_field(nb, (w, h), cues.relation, res, sharpness)
            else:
                context_map = np.zeros((res, res), dtype=np.float32)

            grid_target_z = _zscore_peak(target_vec[:grid_len])
            z_thresh = prom_z_base * (prom_z_decay ** (level - 1))
            has_context = float(context_map.max()) > 0.05

            norm_target = _normalize_map(target_map)
            norm_full = _normalize_map(full_map)
            step_ctx_fallback = False
            if grid_target_z >= z_thresh or not has_context:
                fused = w_target * norm_target + w_full * norm_full + (w_ctx * context_map if has_context else 0.0)
            else:
                step_ctx_fallback = True
                used_context_fallback = True
                fused = (1.0 - w_ctx_fallback) * (0.6 * norm_target + 0.4 * norm_full) + w_ctx_fallback * context_map

            if stage1_boxes and prior_w > 0.0:
                prior_map = _box_prior_map(nb, stage1_boxes, (w, h), res, prior_sigma)
                fused = (1.0 - prior_w) * _normalize_map(fused) + prior_w * prior_map
            else:
                fused = _normalize_map(fused)

            node["final_heatmap"] = fused

            # Compute per-window fused semantic score & OWN per-window z-score (fixes P0-2!)
            sem_vec = 0.65 * target_vec + 0.35 * full_vec
            grid_sems_sorted = np.sort(sem_vec[:grid_len])[::-1]
            last_margin = (
                float(grid_sems_sorted[0] - grid_sems_sorted[1]) if len(grid_sems_sorted) >= 2 else 0.0
            )
            grid_sem_z = _zscores(sem_vec[:grid_len])
            ctx_weight_cand = 0.25 if has_context else 0.0

            win_trace_rows = []
            for idx_w, wb in enumerate(win_boxes):
                sem = float(sem_vec[idx_w])
                ctx_val = _subpatch_heatmap_mean(context_map, nb, wb) if has_context else 0.0
                ctx_bonus = ctx_weight_cand * ctx_val
                cand_score = (1.0 - ctx_weight_cand) * sem + ctx_bonus
                is_s1_extra = level == 1 and stage1_eval_box is not None and idx_w == grid_len
                own_z = float(grid_sem_z[idx_w]) if idx_w < grid_len else 0.0
                win_trace_rows.append(
                    {
                        "bbox": wb,
                        "target_score": round(float(target_vec[idx_w]), 4),
                        "full_score": round(float(full_vec[idx_w]), 4),
                        "lm_score": round(float(lm_first_vec[idx_w]), 4) if lm_first_vec is not None else None,
                        "sem_score": round(sem, 4),
                        "sem_z": round(own_z, 3),
                        "ctx_bonus": round(ctx_bonus, 4),
                        "fused_score": round(cand_score, 4),
                        "is_stage1_probe": is_s1_extra,
                    }
                )
                if is_s1_extra:
                    stage1_eval_score = cand_score
                    continue
                if cand_score > best_search_score:
                    best_search_score = cand_score
                    best_search_sem = sem
                    best_search_ctx_bonus = ctx_bonus
                    best_search_z = own_z
                    best_search_box = wb

            children_trace = []
            # Early stop requires level >= 2 AND winning window's OWN z-score + focused area
            if (
                level >= 2
                and best_search_z >= early_stop_z
                and best_search_sem >= early_stop_min
                and (area(best_search_box) / img_area) <= max_stop_ratio
            ):
                early_stop_reason = "z_and_area"
                step_traces.append(
                    {
                        "step": node_idx + 1,
                        "level": level,
                        "node_bbox": nb,
                        "target_z": round(grid_target_z, 3),
                        "used_context_fallback": step_ctx_fallback,
                        "windows": win_trace_rows,
                        "children": [],
                    }
                )
                break

            if min(nb[2] - nb[0], nb[3] - nb[1]) > smallest_size:
                sub_patches = split_4subpatches(nb, overlap=overlap)
                sub_scores = [0.0] * len(sub_patches)
                cur = node
                total_w = 0.0
                while True:
                    depth_dist = level - cur["scale_level"]
                    w_lvl = 0.5 ** depth_dist
                    total_w += w_lvl
                    cur_map = cur["final_heatmap"]
                    cur_box = cur["bbox"]
                    for i, sp in enumerate(sub_patches):
                        sub_scores[i] += w_lvl * _subpatch_heatmap_mean(cur_map, cur_box, sp)
                    if cur["parent_index"] == -1:
                        break
                    cur = search_path[cur["parent_index"]]
                sub_scores = [s / max(1e-8, total_w) for s in sub_scores]

                for sp, sc in zip(sub_patches, sub_scores, strict=True):
                    tie += 1
                    children_trace.append({"bbox": sp, "priority": round(sc, 4)})
                    queue.put(
                        _Prioritize(
                            -sc,
                            tie,
                            {
                                "bbox": sp,
                                "scale_level": level + 1,
                                "score": sc,
                                "parent_index": node_idx,
                            },
                        )
                    )

            step_traces.append(
                {
                    "step": node_idx + 1,
                    "level": level,
                    "node_bbox": nb,
                    "target_z": round(grid_target_z, 3),
                    "used_context_fallback": step_ctx_fallback,
                    "windows": win_trace_rows,
                    "children": children_trace,
                }
            )
        else:
            if queue.empty() and len(search_path) < max_steps:
                early_stop_reason = "queue_exhausted"

        # Search-First confidence = peak semantic match + final-level top1-top2 decision margin
        search_confidence = float(best_search_sem + last_margin)
        conf_thresh = float(v.get("confidence_threshold", 0.24))
        escalated = (is_selective or is_cascade) and (search_confidence < conf_thresh)

        # Determine whether Stage-1 matched-scale verification runs now
        use_s1_now = (
            s1_candidate is not None
            and (prior_w > 0.0 or is_fusion or (is_cascade and escalated))
        )
        s1_for_verify = s1_candidate if use_s1_now else None

        # Matched-Scale Visual-Evidence Verification Gate (fixes P0-1 & P0-3!)
        kept_stage1 = False
        jumped_from_stage1 = False
        stage1_matched_sem: float | None = None
        search_matched_sem: float | None = None
        matched_sem_margin: float | None = None
        score_margin: float | None = (
            best_search_score - stage1_eval_score if stage1_eval_score is not None else None
        )

        if s1_for_verify is not None:
            s1_raw = s1_for_verify
            stage1_matched_sem, search_matched_sem, matched_sem_margin = self._matched_scale_verify(
                image, s1_raw, best_search_box, text_queries, target_idx
            )
            siglip_views += 2

            if is_fusion or is_cascade:
                # Fusion/escalated-cascade keeps BOTH hypotheses for _assemble_proposals
                final_target_box = best_search_box
                final_target_score = best_search_score
            else:
                visual_override = matched_sem_margin > verify_margin and best_search_z >= min_rescue_z
                if visual_override:
                    final_target_box = best_search_box
                    final_target_score = best_search_score
                    jumped_from_stage1 = iou(best_search_box, s1_raw) < 0.25
                else:
                    final_target_box = [int(round(c)) for c in s1_raw]
                    final_target_score = stage1_eval_score if stage1_eval_score is not None else stage1_matched_sem
                    kept_stage1 = True
        else:
            final_target_box = best_search_box
            final_target_score = best_search_score

        if best_landmark_box is None and use_decomp and inp.reference_objects and (
            prior_w > 0.0 or is_fusion or (is_cascade and escalated)
        ):
            ref_box = inp.reference_objects[0].get("bbox")
            if ref_box and area(ref_box) > 0:
                best_landmark_box = [int(round(c)) for c in ref_box]

        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        return VisualWorkingMemory(
            cues=cues,
            target_box=final_target_box,
            target_score=float(final_target_score),
            best_search_box=best_search_box,
            best_search_score=float(best_search_score),
            semantic_score=float(best_search_sem),
            context_bonus=float(best_search_ctx_bonus),
            peak_z=float(best_search_z),
            stage1_eval_score=float(stage1_eval_score) if stage1_eval_score is not None else None,
            stage1_matched_sem=stage1_matched_sem,
            search_matched_sem=search_matched_sem,
            score_margin=float(score_margin) if score_margin is not None else None,
            matched_sem_margin=matched_sem_margin,
            kept_stage1=kept_stage1,
            jumped_from_stage1=jumped_from_stage1,
            last_margin=float(last_margin),
            search_confidence=search_confidence,
            escalated=escalated,
            fusion_used=False,
            stage1_box=[int(round(c)) for c in s1_for_verify] if s1_for_verify is not None else None,
            landmark_box=best_landmark_box,
            landmark_score=float(best_landmark_score),
            landmark_z=float(best_landmark_z),
            search_steps=len(search_path),
            early_stop_reason=early_stop_reason,
            used_context_fallback=used_context_fallback,
            siglip_views=siglip_views,
            search_path_boxes=[n["bbox"] for n in search_path],
            step_traces=step_traces,
            search_ms=elapsed_ms,
        )

    def _matched_scale_verify(
        self,
        image: Image.Image,
        s1_raw: list[int],
        best_search_box: list[int],
        text_queries: list[str],
        target_idx: int,
    ) -> tuple[float, float, float]:
        w, h = image.size
        bw = max(96, min(260, int(round(best_search_box[2] - best_search_box[0]))))
        bh = max(96, min(260, int(round(best_search_box[3] - best_search_box[1]))))
        s1_cx, s1_cy = 0.5 * (s1_raw[0] + s1_raw[2]), 0.5 * (s1_raw[1] + s1_raw[3])
        vs_cx = 0.5 * (best_search_box[0] + best_search_box[2])
        vs_cy = 0.5 * (best_search_box[1] + best_search_box[3])
        s1_matched_box = _centered_box(s1_cx, s1_cy, bw, bh, (w, h))
        vs_matched_box = _centered_box(vs_cx, vs_cy, bw, bh, (w, h))

        m_scores = self.scorer.score_views(
            [image.crop(tuple(s1_matched_box)), image.crop(tuple(vs_matched_box))],
            text_queries,
        )
        stage1_matched_sem = float(0.65 * m_scores[0, target_idx] + 0.35 * m_scores[0, 0])
        search_matched_sem = float(0.65 * m_scores[1, target_idx] + 0.35 * m_scores[1, 0])
        return stage1_matched_sem, search_matched_sem, search_matched_sem - stage1_matched_sem

    def escalate_with_stage1(
        self,
        image: Image.Image,
        inp: SelectorInput,
        vwm: VisualWorkingMemory,
    ) -> list[CropProposal]:
        """Attach on-demand Stage-1 output to an already-searched low-confidence VWM and fuse crops.

        Reuses the Phase-A Visual A* search tree without re-running SigLIP grid expansions,
        matching vstar_vwm_fusion bit-for-bit on escalated samples.
        """
        t0 = time.perf_counter()
        w, h = image.size
        img_area = float(w * h)
        use_decomp = bool(self.vcfg.get("use_phrase_decomposition", True))
        stage1_failed = bool(((inp.extra or {}).get("stage1") or {}).get("parse_failed"))
        raw_stage1_boxes = (
            []
            if stage1_failed
            else [c["bbox"] for c in inp.candidates if c.get("bbox")]
        )
        raw_stage1_boxes = [b for b in raw_stage1_boxes if 0 < area(b) < 0.92 * img_area]
        s1_raw = raw_stage1_boxes[0] if raw_stage1_boxes else None

        if s1_raw is not None:
            text_queries = [vwm.cues.full_expr]
            if vwm.cues.target_phrase not in text_queries:
                text_queries.append(vwm.cues.target_phrase)
            target_idx = text_queries.index(vwm.cues.target_phrase)
            s1_sem, vs_sem, margin = self._matched_scale_verify(
                image, s1_raw, vwm.best_search_box, text_queries, target_idx
            )
            vwm.stage1_box = [int(round(c)) for c in s1_raw]
            vwm.stage1_matched_sem = s1_sem
            vwm.search_matched_sem = vs_sem
            vwm.matched_sem_margin = margin
            vwm.siglip_views += 2

        if vwm.landmark_box is None and use_decomp and inp.reference_objects:
            ref_box = inp.reference_objects[0].get("bbox")
            if ref_box and area(ref_box) > 0:
                vwm.landmark_box = [int(round(c)) for c in ref_box]

        vwm.search_ms += 1000.0 * (time.perf_counter() - t0)
        self.last_vwm = vwm
        proposals = self._assemble_proposals(inp, vwm)
        if sum(p.token_budget for p in proposals) > inp.budget_local:
            raise ValueError("VStarLiteSelector exceeded its local token budget on cascade escalation")
        return proposals

    def _size_adaptive_scale(self, box: list[int], image_size: tuple[int, int]) -> float:
        v = self.vcfg
        small_exp = float(v.get("target_small_expand", 1.45))
        min_exp = float(v.get("target_min_expand", 1.08))
        ratio = area(box) / max(1.0, float(image_size[0] * image_size[1]))
        t = min(1.0, max(0.0, (ratio - 0.04) / 0.18))
        return small_exp + t * (min_exp - small_exp)

    def _assemble_proposals(self, inp: SelectorInput, vwm: VisualWorkingMemory) -> list[CropProposal]:
        minimum = int(self.cfg["budget"]["min_crop_side_px"])
        v = self.vcfg
        w, h = inp.image_size
        img_area = float(w * h)
        use_decomp = bool(v.get("use_phrase_decomposition", True))
        use_rel_crop = bool(v.get("use_relation_cropping", use_decomp))
        detail_max = float(v.get("detail_max_area_ratio", 0.38))
        ctx_expand = float(v.get("context_expand", 1.15))
        fallback_ctx = float(v.get("fallback_context_expand", 1.45))
        max_ctx_ratio = float(v.get("max_context_area_ratio", 0.58))
        vwm_max_ctx = float(v.get("vwm_max_context_area_ratio", 0.65))
        vwm_min_ctx = float(v.get("vwm_context_min_scale", 1.65))
        vwm_mode = str(v.get("vwm_mode", "single"))

        has_rel = (
            (bool((inp.extra or {}).get("has_relation")) or (vwm.cues.relation is not None))
            if use_rel_crop
            else False
        )

        min_area_r = float(v.get("min_crop_area_ratio", 0.09))
        if vwm.kept_stage1:
            detail_scale = float(v.get("stage1_keep_detail_scale", 1.85))
            rel_fallback_scale = float(v.get("stage1_keep_context_scale", 2.20))
            tight_raw = sanitize_crop_box(vwm.target_box, inp.image_size, scale=detail_scale, minimum=minimum)
        else:
            detail_scale = self._size_adaptive_scale(vwm.target_box, inp.image_size)
            rel_fallback_scale = fallback_ctx
            tight_raw = sanitize_crop_box(vwm.target_box, inp.image_size, scale=detail_scale, minimum=minimum)
            tight_raw = _expand_to_min_area(tight_raw, inp.image_size, minimum, min_area_r)
        tight_box = _shrink_to_max_area(tight_raw, inp.image_size, minimum, detail_max)

        if vwm.landmark_box is not None and has_rel:
            merged = sanitize_crop_box(
                union([vwm.target_box, vwm.landmark_box]),
                inp.image_size,
                scale=ctx_expand,
                minimum=minimum,
            )
            if area(merged) <= img_area * max_ctx_ratio:
                context_box = merged
            else:
                context_box = _asymmetric_context_expand(
                    vwm.target_box, vwm.landmark_box, inp.image_size, minimum, max_ctx_ratio
                )
        elif has_rel:
            ctx_raw = sanitize_crop_box(vwm.target_box, inp.image_size, scale=rel_fallback_scale, minimum=minimum)
            context_box = _shrink_to_max_area(ctx_raw, inp.image_size, minimum, max_ctx_ratio)
        else:
            wider = sanitize_crop_box(tight_box, inp.image_size, scale=vwm_min_ctx, minimum=minimum)
            context_box = _shrink_to_max_area(wider, inp.image_size, minimum, vwm_max_ctx)

        if vwm_mode == "vwm" and inp.budget_local >= 2:
            # Guarantee context_box STRICTLY contains tight_box AND stays within vwm_max_ctx ceiling!
            cand_ctx = context_box
            if area(union([tight_box, cand_ctx])) <= area(tight_box) * 1.05:
                cand_ctx = sanitize_crop_box(tight_box, inp.image_size, scale=vwm_min_ctx, minimum=minimum)
            context_box = _fit_enclosing_box(tight_box, cand_ctx, inp.image_size, minimum, vwm_max_ctx)
            ratio = float(v.get("vwm_target_budget_ratio", 0.65))
            b_tight = max(1, min(inp.budget_local - 1, round(inp.budget_local * ratio)))
            b_ctx = inp.budget_local - b_tight
            return [
                CropProposal(tight_box, b_tight, tag=f"{self.name}_target"),
                CropProposal(context_box, b_ctx, tag=f"{self.name}_context"),
            ]

        if vwm_mode == "selective":
            # Search-First Selective V* (0+B): high-conf -> local crop; low-conf -> full image
            if vwm.escalated:
                return [CropProposal([0, 0, w, h], inp.budget_local, tag=f"{self.name}_global")]
            chosen_box = context_box if has_rel else tight_box
            return [CropProposal(chosen_box, inp.budget_local, tag=f"{self.name}_local")]

        if vwm_mode == "cascade" and not vwm.escalated:
            # High-confidence branch of Search-First Cascade: skip Stage 1, full budget to local crop
            chosen_box = context_box if has_rel else tight_box
            return [CropProposal(chosen_box, inp.budget_local, tag=f"{self.name}_local")]

        if vwm_mode in ("fusion", "cascade"):
            # VWM Dual-Hypothesis Fusion: preserve BOTH Stage-1 Gist and unbiased V* Search
            # inside one compact high-res view so 4B Qwen3.5 resolves ambiguity directly.
            vstar_hyp = context_box if has_rel else tight_box
            if vwm.stage1_box is not None:
                s1_scale = float(
                    v.get("stage1_keep_context_scale", 2.20)
                    if has_rel
                    else v.get("stage1_keep_detail_scale", 1.85)
                )
                s1_hyp = sanitize_crop_box(vwm.stage1_box, inp.image_size, scale=s1_scale, minimum=minimum)
                fused = sanitize_crop_box(union([s1_hyp, vstar_hyp]), inp.image_size, scale=1.05, minimum=minimum)
                max_fusion = float(v.get("fusion_max_area_ratio", 0.55))
                if area(fused) <= img_area * max_fusion:
                    vwm.fusion_used = True
                    return [CropProposal(fused, inp.budget_local, tag=self.name)]
                # Opposite-corner hypotheses exceed fusion cap: conservative matched-scale tie-break
                ov_margin = float(v.get("fusion_override_margin", 0.08))
                min_z = float(v.get("stage1_min_rescue_z", 1.00))
                if (vwm.matched_sem_margin or 0.0) > ov_margin and vwm.peak_z >= min_z:
                    vwm.jumped_from_stage1 = iou(vstar_hyp, vwm.stage1_box) < 0.25
                    return [CropProposal(vstar_hyp, inp.budget_local, tag=self.name)]
                vwm.kept_stage1 = True
                return [CropProposal(s1_hyp, inp.budget_local, tag=self.name)]
            return [CropProposal(vstar_hyp, inp.budget_local, tag=self.name)]

        chosen_box = context_box if has_rel else tight_box
        return [CropProposal(chosen_box, inp.budget_local, tag=self.name)]

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        if inp.budget_local <= 0:
            raise ValueError("VStarLiteSelector requires a positive local token budget")
        image = self._load_image(inp)
        vwm = self.search(image, inp)
        self.last_vwm = vwm
        proposals = self._assemble_proposals(inp, vwm)
        if sum(p.token_budget for p in proposals) > inp.budget_local:
            raise ValueError("VStarLiteSelector exceeded its local token budget")
        return proposals


def build_vstar_selector(
    cfg: dict[str, Any],
    vstar_yaml: dict[str, Any],
    variant: str = "vstar_gist_single",
    scorer: CueScorerProtocol | None = None,
) -> VStarLiteSelector:
    """Instantiate a named V* variant by merging base vstar defaults with variant overrides."""
    merged = dict(vstar_yaml.get("vstar", {}))
    overrides = (vstar_yaml.get("variants") or {}).get(variant, {})
    merged.update(overrides)
    return VStarLiteSelector(cfg=cfg, vstar_cfg=merged, scorer=scorer, name=variant)


def register_vstar_selectors(
    vstar_yaml: dict[str, Any] | None = None,
    scorer: CueScorerProtocol | None = None,
) -> None:
    """Register all V* variants into CropREC's global selector registry without editing existing files."""
    if vstar_yaml is None:
        import yaml

        default_path = Path("configs/vstar_default.yaml")
        vstar_yaml = yaml.safe_load(default_path.read_text()) if default_path.exists() else {}
    variants = list((vstar_yaml.get("variants") or {}).keys()) or ["vstar_gist_single"]
    for variant in variants:
        register_selector(
            variant,
            lambda cfg, _v=variant, _y=vstar_yaml, _s=scorer: build_vstar_selector(cfg, _y, _v, _s),
        )
