"""ANN (non-LLM) image backends: YOLOS ROI detection and BiRefNet bill
segmentation, driven as requests by the preprocess pipeline. Public
checkpoints (constants below); the torch/cv2 stacks import lazily so this
module remains lightweight (executing it requires the [local] extra)."""

from __future__ import annotations

import logging
import threading

from pathlib import Path

from billocr.schemas.request_types import ImageRequest

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

LOGGER = logging.getLogger("image_models")

YOLOS_MODEL = "hustvl/yolos-small"
BIREFNET_MODEL = "ZhengPeng7/BiRefNet"
SCORE_THRESHOLD = 0.35
PAD_FRAC = 0.10
MASK_THRESHOLD = 0.5
BILL_LABELS = frozenset({"book"})
NOT_BILL_LABELS = frozenset({"person"})
COCO_BOOK_ID = 84
COCO_PERSON_ID = 1

_inference_lock = threading.Lock()
_yolos_processor = None
_yolos_model = None
_yolos_device: str | None = None
_yolos_ids = (frozenset(), frozenset())
_birefnet_model = None
_birefnet_tf = None
_birefnet_dev: str | None = None


def _yolos() -> tuple:
    """Shared YOLOS processor, model, device, and label identifiers (loaded
    once)."""
    global _yolos_processor, _yolos_model, _yolos_device, _yolos_ids
    if _yolos_model is None:
        import torch
        from transformers import AutoImageProcessor, YolosForObjectDetection

        with _inference_lock:
            if _yolos_model is None:
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                _yolos_processor = AutoImageProcessor.from_pretrained(YOLOS_MODEL)
                _yolos_model = YolosForObjectDetection.from_pretrained(
                    YOLOS_MODEL
                ).to(dev).eval()
                _yolos_device = dev
                id2label = getattr(_yolos_model.config, "id2label", None) or {}
                bill = {
                    int(k)
                    for k, v in id2label.items()
                    if isinstance(v, str) and v.strip().lower() in BILL_LABELS
                }
                not_bill = {
                    int(k)
                    for k, v in id2label.items()
                    if isinstance(v, str) and v.strip().lower() in NOT_BILL_LABELS
                }
                _yolos_ids = (
                    frozenset(bill) or frozenset({COCO_BOOK_ID}),
                    frozenset(not_bill) or frozenset({COCO_PERSON_ID}),
                )
                LOGGER.info("YOLOS ready on %s", dev)
    return _yolos_processor, _yolos_model, _yolos_device, _yolos_ids


def yolos_detect(
    request: ImageRequest,
) -> "tuple[np.ndarray, tuple[int, int, int, int]]":
    """One bill photo (the request's image path) -> (ROI crop, ROI box).

    Selects among the confident YOLOS detections by bill label first, then
    the largest non-person box, then the full frame; the selected box is
    padded and clamped to the image boundaries.
    """
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    name = Path(request.content[0].image).name
    pil = Image.open(request.content[0].image).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    proc, model, dev, (bill_ids, not_bill_ids) = _yolos()
    with _inference_lock, torch.no_grad():
        inputs = proc(images=pil, return_tensors="pt").to(dev)
        out = model(**inputs)

    probs = out.logits.softmax(-1)[0, :, :-1]
    scores, labels = probs.max(-1)
    scores = scores.cpu().numpy()
    labels = labels.cpu().numpy()

    cx, cy, bw, bh = out.pred_boxes[0].cpu().unbind(-1)
    x1 = ((cx - bw / 2) * w).numpy()
    y1 = ((cy - bh / 2) * h).numpy()
    x2 = ((cx + bw / 2) * w).numpy()
    y2 = ((cy + bh / 2) * h).numpy()
    areas = (x2 - x1) * (y2 - y1)

    confident = scores > SCORE_THRESHOLD
    bill_arr = np.asarray(sorted(bill_ids), dtype=np.int64)
    not_bill_arr = np.asarray(sorted(not_bill_ids), dtype=np.int64)
    pool = np.flatnonzero(confident & np.isin(labels, bill_arr))
    if pool.size == 0:
        pool = np.flatnonzero(confident & ~np.isin(labels, not_bill_arr))
        if pool.size:
            LOGGER.warning(
                "%s: no '%s' detection; falling back to largest non-person box",
                name,
                "/".join(sorted(BILL_LABELS)),
            )
    if pool.size == 0:
        LOGGER.warning("%s: no usable detection; segmenting full frame", name)
        return bgr.copy(), (0, 0, w, h)

    i = int(pool[int(np.argmax(areas[pool]))])
    pad_x = int((x2[i] - x1[i]) * PAD_FRAC)
    pad_y = int((y2[i] - y1[i]) * PAD_FRAC)
    rx1, ry1 = max(0, int(x1[i]) - pad_x), max(0, int(y1[i]) - pad_y)
    rx2, ry2 = min(w, int(x2[i]) + pad_x), min(h, int(y2[i]) + pad_y)
    rx2 = min(max(rx2, rx1 + 2), w)
    ry2 = min(max(ry2, ry1 + 2), h)
    return bgr[ry1:ry2, rx1:rx2].copy(), (rx1, ry1, rx2, ry2)


def _birefnet() -> tuple:
    """Shared BiRefNet model, transform, and device (loaded once)."""
    global _birefnet_model, _birefnet_tf, _birefnet_dev
    if _birefnet_model is None:
        import torch
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        with _inference_lock:
            if _birefnet_model is None:
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                _birefnet_tf = transforms.Compose(
                    [
                        transforms.Resize((1024, 1024)),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                        ),
                    ]
                )
                _birefnet_model = AutoModelForImageSegmentation.from_pretrained(
                    BIREFNET_MODEL, trust_remote_code=True
                ).to(dev).eval()
                if dev == "cuda":
                    _birefnet_model = _birefnet_model.half()
                _birefnet_dev = dev
                LOGGER.info("BiRefNet ready on %s", dev)
    return _birefnet_model, _birefnet_tf, _birefnet_dev


def fill_mask_holes(mask: "np.ndarray") -> "np.ndarray":
    """Flood-fills the background from the four border corners and inverts
    the mask: enclosed holes within the document become foreground."""
    import cv2
    import numpy as np

    h, w = mask.shape[:2]
    flood = mask.copy()
    ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if flood[seed[1], seed[0]] == 0:
            cv2.floodFill(flood, ff, seed, 255)
    filled = mask.copy()
    filled[flood == 0] = 255
    return filled


def birefnet_segment(roi_pil: "Image.Image") -> "np.ndarray":
    """Bill foreground mask (uint8 0/255) for one ROI image: the BiRefNet
    sigmoid probability map resized to the ROI, thresholded, and
    morphologically refined (close/open, hole filling, erosion)."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    model, tf, dev = _birefnet()
    inp = tf(roi_pil).unsqueeze(0).to(dev)
    if dev == "cuda":
        inp = inp.half()
    with _inference_lock, torch.no_grad():
        preds = model(inp)[-1].sigmoid().cpu()

    mask_pil = transforms.ToPILImage()(preds[0].float().squeeze())
    mask_pil = mask_pil.resize(roi_pil.size, Image.Resampling.BILINEAR)
    mask = (np.array(mask_pil) > MASK_THRESHOLD * 255).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = fill_mask_holes(mask)
    mask = cv2.erode(mask, kernel, iterations=1)
    return mask


def birefnet_request(request: ImageRequest) -> "np.ndarray":
    """Path-based entry point to birefnet_segment (using the request's image
    part)."""
    from PIL import Image

    return birefnet_segment(Image.open(request.content[0].image).convert("RGB"))