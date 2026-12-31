"""
Mask Composer module combining person detection, clothing segmentation, soft edge refinement,
and region locking into the final inpainting mask with visual debug mask export support.
"""

import logging
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np
import cv2

from undress_pipeline.runtime.checkpoint_manager import CheckpointManager
from undress_pipeline.mask.person_detector import PersonDetector
from undress_pipeline.mask.clothing_segmentor import ClothingSegmentor
from undress_pipeline.mask.edge_refiner import EdgeRefiner
from undress_pipeline.mask.region_lock import RegionLock

logger = logging.getLogger(__name__)

FACE_CATEGORY = 13


def face_bbox_from_parse_map(parse_map: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box (x1, y1, x2, y2) of the parsed face region, or None."""
    ys, xs = np.where(parse_map == FACE_CATEGORY)
    if xs.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def render_debug_overlay(image: np.ndarray, mask_results: Dict[str, Any]) -> np.ndarray:
    """
    Debug overlay that needs NO models loaded:
      Red   = protected regions (face, hair, skin, background)
      Green = target clothing (inpaint region)
    """
    vis_image = image.copy()

    protection = mask_results["protection_mask"] > 0
    target = mask_results["final_binary_mask"] > 0

    red = np.zeros_like(vis_image)
    red[:, :] = [255, 0, 0]
    green = np.zeros_like(vis_image)
    green[:, :] = [0, 255, 0]

    if np.any(protection):
        vis_image[protection] = cv2.addWeighted(
            vis_image[protection], 0.6, red[protection], 0.4, 0
        )
    if np.any(target):
        vis_image[target] = cv2.addWeighted(
            vis_image[target], 0.5, green[target], 0.5, 0
        )

    for (x1, y1, x2, y2) in mask_results.get("boxes", []):
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (255, 255, 0), 2)

    return vis_image

class MaskComposer:
    """Master Mask Composition pipeline enforcing target=clothing-only rule."""

    def __init__(self, checkpoint_mgr: CheckpointManager, allow_fallback: bool = False):
        self.checkpoint_mgr = checkpoint_mgr
        self.allow_fallback = allow_fallback

        self.person_detector = PersonDetector(checkpoint_mgr, allow_fallback=allow_fallback)
        self.clothing_segmentor = ClothingSegmentor(checkpoint_mgr, allow_fallback=allow_fallback)
        self.edge_refiner = EdgeRefiner(checkpoint_mgr, allow_fallback=allow_fallback)
        # 1px guard only: a large margin used to eat straps/sleeves
        self.region_lock = RegionLock(safety_margin_px=1)

        # Mask shaping
        self.soft_threshold = 0.25   # include low-confidence garment pixels (straps)
        self.closing_px = 6          # bridge thin straps into the garment body
        self.dilation_px = 7         # cover seams / garment outline
        self.blur_radius = 5         # feather (was 9 -> halo)

    def compose_mask(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Processes an RGB image frame end-to-end to generate final clothing inpainting mask.

        Returns dict containing:
         - 'final_binary_mask': (H, W) uint8 (255 for target clothing, 0 elsewhere)
         - 'final_alpha_mask': (H, W) float32 (0.0 to 1.0 soft mask)
         - 'parse_map': (H, W) ATR-18 category map
         - 'protection_mask': (H, W) uint8 locked region mask
         - 'raw_clothing_mask': (H, W) uint8 human-parsing clothing mask
         - 'boxes': person bounding boxes list
         - 'face_box': face bbox derived from the parse map
         - 'has_target': bool
        """
        h, w = image.shape[:2]

        # 1. Person Detection
        boxes = self.person_detector.detect(image)

        # 2. Human parsing -> clothing mask (argmax + low-confidence garment pixels)
        parse_map = self.clothing_segmentor.parse_image(image)
        raw_clothing_mask = self.clothing_segmentor.get_soft_clothing_mask(
            parse_map, threshold=self.soft_threshold
        )

        # 2b. Close holes so thin straps/belts join the garment body
        close_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.closing_px * 2 + 1, self.closing_px * 2 + 1)
        )
        raw_clothing_mask = cv2.morphologyEx(raw_clothing_mask, cv2.MORPH_CLOSE, close_k)

        # 3. Region lock: background / face / hair / sunglasses only
        protection_mask = self.region_lock.generate_protection_mask(parse_map)

        # 4. Target = clothing AND NOT hard-protected
        constrained_clothing_mask = cv2.bitwise_and(
            raw_clothing_mask, cv2.bitwise_not(protection_mask)
        )

        # 5. Soft edge refinement (wider dilation, tighter feather)
        final_binary_raw, final_alpha_raw = self.edge_refiner.refine_edges(
            image=image,
            binary_mask=constrained_clothing_mask,
            dilation_px=self.dilation_px,
            blur_radius=self.blur_radius,
        )

        # 6. Re-enforce region lock
        protection_not = cv2.bitwise_not(protection_mask)
        final_binary = cv2.bitwise_and(final_binary_raw, protection_not)
        final_alpha = final_alpha_raw * (protection_not.astype(np.float32) / 255.0)

        return {
            "final_binary_mask": final_binary,
            "final_alpha_mask": final_alpha,
            "parse_map": parse_map,
            "protection_mask": protection_mask,
            "raw_clothing_mask": raw_clothing_mask,
            "boxes": boxes,
            "face_box": face_bbox_from_parse_map(parse_map),
            "has_target": bool(np.any(final_binary > 0)),
        }

    def generate_debug_visualization(self, image: np.ndarray, mask_results: Dict[str, Any]) -> np.ndarray:
        """Model-free debug overlay (Red=protected, Green=target clothing)."""
        return render_debug_overlay(image, mask_results)

    def export_debug_mask(self, image: np.ndarray, mask_results: Dict[str, Any], output_path: Path) -> None:
        """Export visual debug mask image to file."""
        debug_vis = self.generate_debug_visualization(image, mask_results)
        cv2.imwrite(str(output_path), cv2.cvtColor(debug_vis, cv2.COLOR_RGB2BGR))
        logger.info(f"Exported debug mask visualization to {output_path}")
