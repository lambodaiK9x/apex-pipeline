"""
Human Parsing / Clothing Segmentation.

Backends, in order of preference:

1. ``schp``  — Self-Correction Human Parsing (ATR-18). Only usable when the
   checkpoint unpickles into a callable ``torch.nn.Module`` (the public
   ``schp-atr.pth`` is a bare ``state_dict`` of the CE2P network and needs the
   SMPL/Human-Toolkit model code to instantiate, so this path is rarely hit).
2. ``segformer`` — ``mattmdjaga/segformer_b2_clothes`` (SegFormer B2 fine-tuned
   on the clothes-segmentation dataset). ~110 MB, downloads from the public HF
   hub, runs in tens of milliseconds per frame. This is the real, working
   default.
3. ``synthetic`` — geometric rectangles, only with ``--allow-fallback``.

Every backend is normalised into the ATR-18 label space defined below so that
``CLOTHING_CATEGORIES`` / ``PROTECTED_CATEGORIES`` / ``RegionLock`` stay valid.

IMPORTANT (previous bug): the old code assigned the raw ``dict`` returned by
``torch.load(...)`` to ``self.model`` and then *silently* fell through to the
synthetic rectangle generator because ``isinstance(self.model, dict)`` is true.
That meant a production run inpainting a fake rectangle while logging "model
loaded successfully". That silent path is gone.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Set

import cv2
import numpy as np

from undress_pipeline.runtime.checkpoint_manager import CheckpointManager

logger = logging.getLogger(__name__)

# ATR-18 category mapping (internal canonical label space)
ATR_CLASSES = {
    0: "Background",
    1: "Hat",
    2: "Hair",
    3: "Glove",
    4: "Sunglasses",
    5: "Upper-clothes",
    6: "Dress",
    7: "Coat",
    8: "Socks",
    9: "Pants",
    10: "Torso-skin",
    11: "Scarf",
    12: "Skirt",
    13: "Face",
    14: "Left-arm",
    15: "Right-arm",
    16: "Left-leg",
    17: "Right-leg",
    18: "Shoes",
}

# Categories considered target clothing for undressing / inpaint reconstruction
CLOTHING_CATEGORIES: Set[int] = {5, 6, 7, 9, 11, 12}

# Hard-protected regions that must NEVER be touched: background, hair,
# sunglasses, face. (Limbs/skin are NOT listed here on purpose: they are never
# clothing anyway, and including them used to erode straps/sleeves that touch
# arms, leaving garments half-inpainted.)
PROTECTED_CATEGORIES: Set[int] = {0, 2, 3, 4, 13}

# Skin / limbs: not target clothing, but must not shrink the clothing mask.
SKIN_CATEGORIES: Set[int] = {10, 14, 15, 16, 17}

# Face + hair only (used to keep the soft alpha feather from leaking onto them)
FACE_HAIR_CATEGORIES: Set[int] = {2, 3, 4, 13}

# segformer_b2_clothes label indices that represent clothing
SEGFORMER_CLOTHING_IDS = [4, 5, 6, 7, 8, 14]  # upper, skirt, pants, dress, belt, scarf

# segformer_b2_clothes label -> ATR-18 label
# 0 Background, 1 Hat, 2 Hair, 3 Sunglasses, 4 Upper-clothes, 5 Skirt,
# 6 Pants, 7 Dress, 8 Belt, 9 Shoes, 10 Face, 11 Legs, 12 Arms, 13 Bag, 14 Scarf
SEGFORMER_TO_ATR = np.array(
    [
        0,   # Background
        1,   # Hat
        2,   # Hair
        4,   # Sunglasses
        5,   # Upper-clothes
        12,  # Skirt
        9,   # Pants
        6,   # Dress
        5,   # Belt -> treated as upper garment
        18,  # Shoes
        13,  # Face
        16,  # Legs -> Left-leg
        14,  # Arms -> Left-arm
        0,   # Bag -> background (protected)
        11,  # Scarf
    ],
    dtype=np.uint8,
)


class ClothingSegmentor:
    """Human parser producing an ATR-18 style category map for each frame."""

    def __init__(self, checkpoint_mgr: CheckpointManager, allow_fallback: bool = False):
        self.checkpoint_mgr = checkpoint_mgr
        self.allow_fallback = allow_fallback
        self.backend: Optional[str] = None
        self.model = None
        self.processor = None
        self.device = "cpu"
        self.dtype = None
        self.ckpt_path: Optional[Path] = None
        self.last_clothing_prob = None  # (H, W) float32 probability of "is clothing"
        self._init_model()

    # ------------------------------------------------------------------

    def _init_model(self):
        import torch
        if torch.cuda.is_available():
            self.device = "cuda"

        schp_error = None
        if self._try_init_schp():
            return

        try:
            if self._try_init_segformer():
                return
        except Exception as e:
            schp_error = e

        if not self.allow_fallback:
            raise RuntimeError(
                "[PRODUCTION MODE ERROR] No usable human-parsing backend.\n"
                f"  - segformer_clothes: {schp_error or 'unavailable'}\n"
                f"  - schp_atr         : {self.ckpt_path or 'unavailable'}\n"
                "Run with --download-weights (or on Colab/Kaggle) to fetch "
                "'mattmdjaga/segformer_b2_clothes', or pass --allow-fallback."
            )

        logger.warning(
            "No human-parsing model available — using the SYNTHETIC rectangle "
            "generator (--allow-fallback). Output is NOT a real segmentation."
        )

    def _try_init_schp(self) -> bool:
        """Load SCHP only if the checkpoint really yields a callable module."""
        # Do NOT call ensure_model() here: it would trigger a 200 MB download
        # for a backend that the published checkpoint usually cannot feed.
        try:
            if not self.checkpoint_mgr.is_model_available("schp_atr"):
                return False
            path = self.checkpoint_mgr.get_checkpoint_path("schp_atr")
        except Exception as e:
            logger.debug(f"SCHP checkpoint unavailable: {e}")
            return False

        self.ckpt_path = path
        if not (path and path.is_file() and path.stat().st_size > 0):
            return False

        try:
            import torch
            loaded = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception as e:
            logger.info(f"SCHP checkpoint could not be unpickled ({e}); skipping SCHP backend.")
            return False

        if not isinstance(loaded, torch.nn.Module):
            logger.info(
                "Skipping SCHP backend: '%s' is a %s, not a torch.nn.Module "
                "(needs the Self-Correction-Human-Parsing model code to instantiate).",
                path.name, type(loaded).__name__,
            )
            return False

        self.model = loaded.to(self.device).eval()
        self.backend = "schp"
        logger.info(f"SCHP ATR-18 module loaded from {path} on {self.device}")
        return True

    def _try_init_segformer(self) -> bool:
        """Load the SegFormer clothes parser (real, reliable backend)."""
        path = self.checkpoint_mgr.ensure_model(
            "segformer_clothes", allow_fallback=self.allow_fallback
        )
        if not (path and path.exists() and any(path.iterdir())):
            raise RuntimeError(f"segformer_clothes snapshot missing at {path}")

        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        # Always float32: the processor emits float32 pixel_values, and the B2
        # parser is tiny (~110 MB) so fp16 buys nothing and mismatched dtypes
        # crash conv2d with "Input type (float) and bias type (c10::Half)...".
        self.dtype = torch.float32
        self.processor = SegformerImageProcessor.from_pretrained(str(path))
        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(str(path), torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.backend = "segformer"
        logger.info(f"SegFormer clothes parser loaded from {path} on {self.device} ({self.dtype})")
        return True

    # ------------------------------------------------------------------

    def parse_image(self, image: np.ndarray) -> np.ndarray:
        """
        Run human parsing on an RGB image.

        Returns a 2D uint8 array (H, W) of ATR-18 category indices.
        """
        h, w = image.shape[:2]
        self.last_clothing_prob = None

        if self.backend == "schp" and self.model is not None:
            parse_map = self._parse_schp(image)
            if parse_map is not None:
                return parse_map
        elif self.backend == "segformer" and self.model is not None:
            parse_map = self._parse_segformer(image)
            if parse_map is not None:
                return parse_map

        return self._synthetic_parse_map(h, w)

    def _parse_schp(self, image: np.ndarray) -> Optional[np.ndarray]:
        try:
            import torch
            import cv2

            h, w = image.shape[:2]
            img_resized = cv2.resize(image, (473, 473))
            img_normalized = (
                img_resized.astype(np.float32) / 255.0 - [0.485, 0.456, 0.406]
            ) / [0.229, 0.224, 0.225]
            img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

            with torch.inference_mode():
                output = self.model(img_tensor)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                parse_small = torch.argmax(output, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

            return cv2.resize(parse_small, (w, h), interpolation=cv2.INTER_NEAREST)
        except Exception as e:
            logger.error(f"SCHP inference failed: {e}")
            if not self.allow_fallback:
                raise
            return None

    def _parse_segformer(self, image: np.ndarray) -> Optional[np.ndarray]:
        try:
            import torch
            import torch.nn.functional as F
            from PIL import Image

            h, w = image.shape[:2]
            self.last_clothing_prob = None
            # 768x768 instead of 512x512 -> thin straps / garment edges survive
            try:
                inputs = self.processor(
                    images=Image.fromarray(image), return_tensors="pt",
                    size={"height": 768, "width": 768},
                )
            except Exception:
                inputs = self.processor(images=Image.fromarray(image), return_tensors="pt")
            # Match the model's device AND floating dtype (processor gives float32)
            model_dtype = self.dtype or next(self.model.parameters()).dtype
            inputs = {
                k: (v.to(self.device, dtype=model_dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inputs.items()
            }

            with torch.inference_mode():
                logits = self.model(**inputs).logits  # (1, C, h/4, w/4)
                upsampled = F.interpolate(
                    logits.float(), size=(h, w), mode="bilinear", align_corners=False
                )
                probs = torch.softmax(upsampled, dim=1)
                clothing_idx = torch.tensor(SEGFORMER_CLOTHING_IDS, device=probs.device)
                self.last_clothing_prob = (
                    probs.index_select(1, clothing_idx).sum(dim=1)[0].cpu().numpy().astype(np.float32)
                )
                seg = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

            seg = np.clip(seg, 0, len(SEGFORMER_TO_ATR) - 1)
            return SEGFORMER_TO_ATR[seg]
        except Exception as e:
            logger.error(f"SegFormer inference failed: {e}")
            if not self.allow_fallback:
                raise
            return None

    @staticmethod
    def _synthetic_parse_map(h: int, w: int) -> np.ndarray:
        """Geometric stand-in used only in --allow-fallback demo mode."""
        parse_map = np.zeros((h, w), dtype=np.uint8)

        cx1, cy1, cx2, cy2 = int(w * 0.25), int(h * 0.1), int(w * 0.75), int(h * 0.9)
        bh, bw = cy2 - cy1, cx2 - cx1

        parse_map[cy1:cy1 + int(bh * 0.2), cx1:cx2] = 13  # Face
        parse_map[cy1:cy1 + int(bh * 0.1), cx1:cx2] = 2   # Hair (over the top of the face)
        parse_map[cy1 + int(bh * 0.2):cy1 + int(bh * 0.55), cx1:cx2] = 5   # Upper-clothes
        parse_map[cy1 + int(bh * 0.55):cy1 + int(bh * 0.85), cx1:cx2] = 9  # Pants
        parse_map[cy1 + int(bh * 0.2):cy1 + int(bh * 0.55), cx1:cx1 + int(bw * 0.15)] = 14  # Left arm
        parse_map[cy1 + int(bh * 0.2):cy1 + int(bh * 0.55), cx2 - int(bw * 0.15):cx2] = 15  # Right arm
        parse_map[cy1 + int(bh * 0.85):cy2, cx1:cx2] = 18  # Shoes

        return parse_map

    # ------------------------------------------------------------------

    def get_clothing_mask(self, parse_map: np.ndarray, target_categories: Optional[Set[int]] = None) -> np.ndarray:
        """Extract a binary clothing mask (255 for target clothes, 0 elsewhere)."""
        targets = target_categories if target_categories is not None else CLOTHING_CATEGORIES
        return (np.isin(parse_map, list(targets)).astype(np.uint8)) * 255

    def get_soft_clothing_mask(
        self, parse_map: np.ndarray, threshold: float = 0.25
    ) -> np.ndarray:
        """
        Union of the argmax clothing mask with low-confidence garment pixels.

        Thin straps / sheer fabric are often argmax'ed as skin, but their
        clothing probability is still ~0.2-0.4. Including them is what makes the
        difference between "bra straps left behind" and a clean mask.
        """
        hard = self.get_clothing_mask(parse_map)
        if self.last_clothing_prob is None:
            return hard
        soft = (self.last_clothing_prob >= threshold).astype(np.uint8) * 255
        return cv2.bitwise_or(hard, soft)
