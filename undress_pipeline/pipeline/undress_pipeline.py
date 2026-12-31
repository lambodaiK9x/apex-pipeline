"""
Master End-to-End Undress Video Pipeline.

Orchestrates video loading, human-parsing mask composition, keyframe selection,
Wan 2.1-VACE inpainting, ArcFace identity candidate ranking, temporal optical
flow propagation, and video writing.

P0 LIFECYCLE MANAGEMENT:
  Phase A: Segmentation & Mask Composition -> release segmentation models
  Phase B: Wan 2.1 VACE inpainting + ArcFace  -> release Wan & ArcFace models
  Phase C: Temporal optical flow propagation  -> encode & export

PERFORMANCE NOTES
-----------------
* Only *keyframes* are sent to Wan; a frame whose clothing mask is empty is
  never sent at all (it would return an identical image at full diffusion cost).
* Phase A can be strided (``mask_interval``) so a long clip does not parse
  every single frame; intermediate frames reuse the nearest keyframe mask.
* The debug-mask video reuses the already-computed masks instead of
  re-instantiating MaskComposer (which used to reload YOLO/SCHP/BiRefNet).
"""

import gc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from undress_pipeline.runtime.checkpoint_manager import CheckpointManager
from undress_pipeline.runtime.lora_loader import LoRALoader
from undress_pipeline.runtime.wan_runtime import WanRuntime, DEFAULT_STEPS, DEFAULT_GUIDANCE
from undress_pipeline.mask.mask_composer import MaskComposer, render_debug_overlay
from undress_pipeline.identity.arcface_ranker import ArcFaceRanker
from undress_pipeline.temporal.propagator import TemporalPropagator

logger = logging.getLogger(__name__)


def safe_cuda_cleanup():
    """Explicitly clean up garbage and CUDA VRAM cache."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def log_memory_stats(stage_name: str):
    """Log CUDA VRAM and system memory usage statistics."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            logger.info(
                f"[{stage_name} VRAM] Allocated: {allocated:.2f} MB | "
                f"Reserved: {reserved:.2f} MB | Max Allocated: {max_alloc:.2f} MB"
            )
        else:
            logger.info(f"[{stage_name} CPU] Memory cleanup executed.")
    except Exception:
        pass


class UndressVideoPipeline:
    """Master Undress-Only Video Pipeline Controller enforcing P0 Phase Lifecycle."""

    def __init__(
        self,
        checkpoint_mgr: CheckpointManager,
        lora_loader: Optional[LoRALoader] = None,
        allow_fallback: bool = False,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE,
    ):
        self.checkpoint_mgr = checkpoint_mgr
        self.lora_loader = lora_loader or LoRALoader()
        self.allow_fallback = allow_fallback
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)

    # ------------------------------------------------------------------

    def process_video(
        self,
        input_video_path: Path,
        output_video_path: Path,
        keyframe_interval: int = 5,
        candidate_count: int = 1,
        debug_masks: bool = False,
        max_frames: int = 0,
        mask_interval: int = 1,
    ) -> Dict[str, Any]:
        """Process a clothed video end-to-end, preserving resolution and FPS."""
        input_path = Path(input_video_path)
        output_path = Path(output_video_path)

        if not input_path.exists():
            if self.allow_fallback:
                logger.warning(
                    f"Input video '{input_path}' not found. Generating synthetic clip for demo testing..."
                )
                return self._process_synthetic_clip(
                    output_path, keyframe_interval, candidate_count, debug_masks
                )
            raise FileNotFoundError(f"Input video file not found: {input_path}")

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open input video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if max_frames and 0 < max_frames < total_frames:
            logger.warning(
                f"--max-frames={max_frames}: processing only the first {max_frames} of "
                f"{total_frames} frames."
            )
            total_frames = max_frames

        logger.info(
            f"Video Loaded: {width}x{height} @ {fps:.2f} FPS | Total Frames: {total_frames}"
        )

        frames_rgb = []
        while len(frames_rgb) < total_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames_rgb:
            raise ValueError(f"No frames read from video file: {input_path}")

        return self.process_frames(
            frames=frames_rgb,
            fps=fps,
            output_video_path=output_path,
            keyframe_interval=keyframe_interval,
            candidate_count=candidate_count,
            debug_masks=debug_masks,
            mask_interval=mask_interval,
        )

    # ------------------------------------------------------------------

    def process_frames(
        self,
        frames: List[np.ndarray],
        fps: float,
        output_video_path: Path,
        keyframe_interval: int = 5,
        candidate_count: int = 1,
        debug_masks: bool = False,
        mask_interval: int = 1,
    ) -> Dict[str, Any]:
        """Process a list of RGB frames using the Phase A -> B -> C lifecycle."""
        num_frames = len(frames)
        h, w = frames[0].shape[:2]
        keyframe_interval = max(1, int(keyframe_interval))

        # =====================================================================
        # PHASE A — SEGMENTATION & MASK COMPOSITION
        # =====================================================================
        keyframe_indices = list(range(0, num_frames, keyframe_interval))
        if (num_frames - 1) not in keyframe_indices:
            keyframe_indices.append(num_frames - 1)

        mask_interval = max(1, int(mask_interval))
        if mask_interval > 1:
            # Only parse keyframes (and the last frame), reuse nearest mask elsewhere
            parse_indices = sorted(set(i for i in keyframe_indices if i % mask_interval == 0) | {num_frames - 1})
        else:
            parse_indices = list(range(num_frames))

        logger.info(
            f"[PHASE A] Segmentation Start: {len(parse_indices)}/{num_frames} frames "
            f"(mask_interval={mask_interval})..."
        )
        log_memory_stats("PHASE A START")

        mask_composer = MaskComposer(self.checkpoint_mgr, allow_fallback=self.allow_fallback)
        alpha_masks: List[Any] = [None] * num_frames
        binary_masks: List[Any] = [None] * num_frames
        face_boxes: Dict[int, Any] = {}
        parsed_results: Dict[int, Dict[str, Any]] = {}
        keep_results = bool(debug_masks)

        for idx in parse_indices:
            m_res = mask_composer.compose_mask(frames[idx])
            alpha_masks[idx] = m_res["final_alpha_mask"]
            binary_masks[idx] = m_res["final_binary_mask"]
            face_boxes[idx] = m_res.get("face_box")
            if keep_results:
                parsed_results[idx] = m_res

        # Fill gaps by nearest parsed frame
        if len(parse_indices) < num_frames:
            known = sorted(parse_indices)
            for idx in range(num_frames):
                if alpha_masks[idx] is not None:
                    continue
                nearest = min(known, key=lambda k: abs(k - idx))
                alpha_masks[idx] = alpha_masks[nearest]
                binary_masks[idx] = binary_masks[nearest]
                if keep_results:
                    parsed_results[idx] = parsed_results[nearest]

        log_memory_stats("PHASE A COMPLETE")
        del mask_composer
        safe_cuda_cleanup()
        logger.info("[PHASE A] Segmentation Complete — Segmentation Models Released")

        logger.info(f"[PHASE B PREP] Selected {len(keyframe_indices)} Keyframes")

        # =====================================================================
        # PHASE B — WAN 2.1 VACE MASKED INPAINTING & ARCFACE RANKING
        # =====================================================================
        inpaint_queue = [k for k in keyframe_indices if bool(np.any(binary_masks[k] > 0))]
        skipped = len(keyframe_indices) - len(inpaint_queue)
        logger.info(
            f"[PHASE B] Wan Inference Start: inpainting {len(inpaint_queue)} keyframe(s) "
            f"({candidate_count} candidate(s) each, {self.num_inference_steps} steps)"
            + (f" — {skipped} keyframe(s) skipped (no clothing detected)" if skipped else "")
        )

        inpainted_keyframes: Dict[int, np.ndarray] = {}
        wan_runtime = None
        arcface_ranker = None

        try:
            if inpaint_queue:
                log_memory_stats("PHASE B WAN LOAD START")
                wan_runtime = WanRuntime(
                    self.checkpoint_mgr,
                    lora_loader=self.lora_loader,
                    allow_fallback=self.allow_fallback,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                )
                log_memory_stats("PHASE B WAN LOAD COMPLETE")

                if int(candidate_count) > 1:
                    arcface_ranker = ArcFaceRanker(
                        self.checkpoint_mgr, allow_fallback=self.allow_fallback
                    )

                for pos, k_idx in enumerate(inpaint_queue, start=1):
                    frame_rgb = frames[k_idx]
                    candidates = []
                    for c_i in range(max(1, int(candidate_count))):
                        seed = 42 + k_idx * 10 + c_i
                        candidates.append(
                            wan_runtime.inpaint_single_frame(
                                image_rgb=frame_rgb,
                                mask_binary=binary_masks[k_idx],
                                alpha_mask=alpha_masks[k_idx],
                                seed=seed,
                            )
                        )

                    if arcface_ranker is not None and len(candidates) > 1:
                        _, best_cand, scores = arcface_ranker.rank_candidates(
                            reference_frame=frame_rgb,
                            candidates=candidates,
                            face_box=face_boxes.get(k_idx),
                        )
                        logger.info(f"  keyframe {k_idx}: ArcFace scores {scores}")
                    else:
                        best_cand = candidates[0]

                    inpainted_keyframes[k_idx] = best_cand
                    logger.info(f"[PHASE B] keyframe {pos}/{len(inpaint_queue)} (frame {k_idx}) done")

            for k_idx in keyframe_indices:
                inpainted_keyframes.setdefault(k_idx, frames[k_idx].copy())

        finally:
            wan_runtime = None
            arcface_ranker = None
            safe_cuda_cleanup()

        logger.info("[PHASE B] Wan Inference Complete — Wan & ArcFace Released")
        log_memory_stats("PHASE B RELEASED")

        # =====================================================================
        # PHASE C — TEMPORAL PROPAGATION & VIDEO EXPORT
        # =====================================================================
        logger.info("[PHASE C] Temporal Propagation Start...")
        temporal_propagator = TemporalPropagator(
            self.checkpoint_mgr, allow_fallback=self.allow_fallback
        )
        final_frames = temporal_propagator.propagate_clip(
            frames=frames,
            keyframe_indices=keyframe_indices,
            inpainted_keyframes=inpainted_keyframes,
            alpha_masks=alpha_masks,
        )
        del temporal_propagator
        safe_cuda_cleanup()

        logger.info(f"[PHASE C] Encoding output video ({w}x{h} @ {fps:.2f} FPS) -> {output_video_path}...")
        output_video_path = Path(output_video_path)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {output_video_path}")
        for frame in final_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

        if debug_masks:
            debug_video_path = output_video_path.parent / f"{output_video_path.stem}_debug_masks.mp4"
            debug_writer = cv2.VideoWriter(str(debug_video_path), fourcc, fps, (w, h))
            for idx, frame in enumerate(frames):
                fallback = {
                    "protection_mask": np.zeros((h, w), np.uint8),
                    "final_binary_mask": (
                        binary_masks[idx] if binary_masks[idx] is not None else np.zeros((h, w), np.uint8)
                    ),
                    "boxes": [],
                }
                vis = render_debug_overlay(frame, parsed_results.get(idx, fallback))
                debug_writer.write(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            debug_writer.release()
            logger.info(f"Exported debug mask video to {debug_video_path}")

        log_memory_stats("PHASE C COMPLETE")
        logger.info(f"Video Processing Complete! Saved to {output_video_path}")
        return {
            "output_path": output_video_path,
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": num_frames,
            "keyframe_count": len(keyframe_indices),
            "inpainted_keyframes": len(inpaint_queue),
        }

    # ------------------------------------------------------------------

    def _process_synthetic_clip(
        self,
        output_video_path: Path,
        keyframe_interval: int,
        candidate_count: int,
        debug_masks: bool,
    ) -> Dict[str, Any]:
        """Generate a synthetic test clip for demo testing."""
        h, w, fps, num_frames = 480, 640, 24.0, 15
        synth_frames = []
        for i in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:, :] = [180 + i * 2, 180, 180]
            synth_frames.append(frame)

        return self.process_frames(
            frames=synth_frames,
            fps=fps,
            output_video_path=output_video_path,
            keyframe_interval=keyframe_interval,
            candidate_count=candidate_count,
            debug_masks=debug_masks,
        )
