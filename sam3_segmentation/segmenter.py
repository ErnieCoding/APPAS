import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

DEFAULT_LOCAL_MODEL = Path(__file__).resolve().parent.parent / "models" / "sam3"
HF_SAM31_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--unsloth--sam3.1" / "snapshots"
DEFAULT_COLORS: dict[str, tuple[int, int, int]] = {
    "screw": (0, 200, 0),
    "hex nut": (255, 100, 0),
}


def resolve_model_path(model_path: str | Path | None) -> str:
    """Resolve model alias ('sam3', 'sam3.1') or explicit path/HF ID."""
    if model_path is None or str(model_path) == "sam3":
        return str(DEFAULT_LOCAL_MODEL) if DEFAULT_LOCAL_MODEL.exists() else "facebook/sam3"
    if str(model_path) in ("sam3.1", "unsloth/sam3.1"):
        snaps = sorted(HF_SAM31_CACHE.glob("*")) if HF_SAM31_CACHE.exists() else []
        return str(snaps[-1]) if snaps else "unsloth/sam3.1"
    return str(model_path)


@dataclass
class Detection:
    """Single segmented object detection."""

    label: str
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray
    centroid: tuple[float, float]


def select_device(device: str = "auto") -> str:
    """Pick the best available compute device ('cuda', 'mps', or 'cpu')."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Sam3Segmenter:
    """Reusable SAM 3 wrapper for text-prompted instance segmentation."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "auto",
        confidence: float = 0.5,
        mask_threshold: float = 0.5,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.device = select_device(device)
        self.confidence = confidence
        self.mask_threshold = mask_threshold

        self.model_path = resolve_model_path(model_path)

        if dtype is None:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.dtype = dtype

        self.model = Sam3Model.from_pretrained(self.model_path, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.processor = Sam3Processor.from_pretrained(self.model_path)
        self._text_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _get_text_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        if prompt not in self._text_cache:
            self._text_cache[prompt] = self.processor(text=prompt, return_tensors="pt").to(self.device)
        return self._text_cache[prompt]

    def segment(
        self,
        frame_bgr: np.ndarray,
        prompts: Iterable[str] = ("screw", "hex nut"),
        confidence: float | None = None,
    ) -> list[Detection]:
        """Run SAM 3 on a BGR OpenCV image and return a list of Detections."""
        thresh = self.confidence if confidence is None else confidence
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        img_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        pixel_values = img_inputs.pixel_values.to(dtype=self.dtype)
        target_sizes = img_inputs.get("original_sizes").tolist()

        with torch.no_grad():
            vision = self.model.get_vision_features(pixel_values=pixel_values)

        detections: list[Detection] = []
        for prompt in prompts:
            text_inputs = self._get_text_inputs(prompt)
            with torch.no_grad():
                outputs = self.model(vision_embeds=vision, **text_inputs)
            result = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=thresh,
                mask_threshold=self.mask_threshold,
                target_sizes=target_sizes,
            )[0]

            masks = result["masks"].cpu().numpy().astype(bool)
            boxes = result["boxes"].float().cpu().numpy()
            scores = result["scores"].float().cpu().numpy()

            for mask, box, score in zip(masks, boxes, scores):
                ys, xs = np.where(mask)
                if len(xs) > 0:
                    cx, cy = float(xs.mean()), float(ys.mean())
                else:
                    cx = float((box[0] + box[2]) / 2.0)
                    cy = float((box[1] + box[3]) / 2.0)
                detections.append(
                    Detection(
                        label=prompt,
                        score=float(score),
                        box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        mask=mask,
                        centroid=(cx, cy),
                    )
                )
        return detections


def annotate_detections(
    frame_bgr: np.ndarray,
    detections: Iterable[Detection],
    colors: dict[str, tuple[int, int, int]] | None = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay semi-transparent masks, centroids, and confidence labels onto a BGR image."""
    palette = {**DEFAULT_COLORS, **(colors or {})}
    overlay = frame_bgr.copy()
    det_list = list(detections)

    for det in det_list:
        color = palette.get(det.label, (0, 255, 255))
        overlay[det.mask] = color

    out = cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)
    for det in det_list:
        color = palette.get(det.label, (0, 255, 255))
        x1, y1 = int(det.box[0]), int(det.box[1])
        cx, cy = int(round(det.centroid[0])), int(round(det.centroid[1]))
        cv2.circle(out, (cx, cy), 4, (255, 255, 255), -1)
        cv2.putText(
            out,
            f"{det.label} {det.score:.2f}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    return out
