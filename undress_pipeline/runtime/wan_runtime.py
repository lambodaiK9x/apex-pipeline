"""
Wan 2.1-VACE-1.3B Masked Inpainting Runtime Engine.

KEY FACTS ABOUT diffusers' WanVACEPipeline (this is where the old code broke):

    pipe(
        video=[PIL, ...],          # NOT `image=`
        mask=[PIL, ...],           # NOT `mask_video=` / `mask_image=`
        height=..., width=...,     # BOTH must be divisible by 16 (8 * patch_size 2)
        num_frames=...,            # DEFAULT IS 81 (!) -> 81-frame generation
        ...
    )

The previous implementation passed `video=` + `mask_video=` (TypeError), never
passed `height` / `width` / `num_frames`, and therefore:

  * `mask_video` was rejected -> a wasted (expensive) failed call every frame.
  * `height`/`width` fell back to 480x832, so a 720x1280 portrait clip was
    squashed / cropped, and any size that was not a multiple of 16 triggered
    "Video height and width should be divisible by 16".
  * `num_frames` fell back to 81, so *each single keyframe* generated an
    81-frame video -> the 45-60 minute per-keyframe runs (111 s/iteration) and
    the "number of frames in the conditioning latents does not match" warning.

This module now always calls the pipeline with an explicit, 16-aligned working
resolution, `num_frames=1`, and the correct keyword names, then resizes the
result back to the original frame size before alpha blending.
"""

import gc
import inspect
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# Must be set BEFORE torch is imported — reduces CUDA allocator fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from undress_pipeline.runtime.environment import get_device_info
from undress_pipeline.runtime.checkpoint_manager import CheckpointManager
from undress_pipeline.runtime.lora_loader import LoRALoader

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = (
    "smooth natural skin, realistic skin texture, matching surrounding skin tone, "
    "photorealistic, soft lighting, high detail, seamless"
)
DEFAULT_NEGATIVE_PROMPT = (
    "clothes, fabric, bra, strap, seam, dress, shirt, pants, text, watermark, "
    "low quality, blurry, artifacts, plastic skin, cartoon"
)
WAN_VACE_REPO = "Wan-AI/Wan2.1-VACE-1.3B-Diffusers"

# Memory budget for Colab/Kaggle T4 (15 GB VRAM, ~30 GB system RAM)
T4_GPU_MEMORY_LIMIT = "10GiB"
T4_CPU_MEMORY_LIMIT = "12GiB"

# WanVACE requires height % 16 == 0 and width % 16 == 0 (vae_scale_factor 8 * patch 2)
WAN_ALIGN = 16

# Working pixel budget for a single inpainted keyframe (~0.59 MP).
# 576x1024 keeps skin detail on a 1080p source while staying fast on a T4.
WAN_MAX_PIXELS = 576 * 1024

DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 6.0


def _log_ram(label: str):
    """Log system RAM and CUDA VRAM stats."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            logger.info(
                f"[{label}] VRAM  allocated={allocated:.1f} MB  reserved={reserved:.1f} MB  max={max_alloc:.1f} MB"
            )
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        logger.info(
            f"[{label}] RAM   used={vm.used / 1024 ** 2:.1f} MB  available={vm.available / 1024 ** 2:.1f} MB  "
            f"({vm.percent:.1f}%)"
        )
    except Exception:
        pass


def align_down(value: float, multiple: int = WAN_ALIGN) -> int:
    """Round `value` DOWN to a multiple of `multiple` (never below `multiple`)."""
    value = int(value)
    return max(multiple, value // multiple * multiple)


def fit_working_size(
    height: int,
    width: int,
    max_pixels: int = WAN_MAX_PIXELS,
    multiple: int = WAN_ALIGN,
) -> tuple:
    """
    Compute an aspect-preserving working resolution that
      * fits inside `max_pixels`,
      * is divisible by `multiple` on both axes (WanVACE hard requirement),
      * never upscales the source frame.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid frame size: {width}x{height}")

    scale = min(1.0, math.sqrt(max_pixels / float(height * width)))
    work_h = align_down(height * scale, multiple)
    work_w = align_down(width * scale, multiple)

    # Guard: never exceed the pixel budget after rounding.
    while work_h * work_w > max_pixels and (work_h > multiple or work_w > multiple):
        if work_h >= work_w:
            work_h = max(multiple, work_h - multiple)
        else:
            work_w = max(multiple, work_w - multiple)
    return work_h, work_w


class WanRuntime:
    """Wan 2.1-VACE-1.3B Masked Inpainting Runtime."""

    def __init__(
        self,
        checkpoint_mgr: CheckpointManager,
        lora_loader: Optional[LoRALoader] = None,
        allow_fallback: bool = False,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE,
        max_pixels: int = WAN_MAX_PIXELS,
    ):
        self.checkpoint_mgr = checkpoint_mgr
        self.lora_loader = lora_loader or LoRALoader()
        self.allow_fallback = allow_fallback
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.max_pixels = int(max_pixels)

        self.env_info = get_device_info()
        self.device = self.env_info["device"]
        self.precision = self.env_info["precision"]
        self.vram_gb = float(self.env_info.get("vram_gb") or 0.0)

        self.pipeline = None
        self.ckpt_path: Optional[Path] = None
        self._using_device_map = False
        self._accepted_kwargs: Optional[set] = None
        self._init_pipeline()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_pipeline(self):
        try:
            self.ckpt_path = self.checkpoint_mgr.ensure_model(
                "wan_2.1_vace_1.3b", allow_fallback=self.allow_fallback
            )

            # Resolve local-repo vs HF repo-id
            if (self.ckpt_path and self.ckpt_path.exists()
                    and self.ckpt_path.is_dir()
                    and any(self.ckpt_path.iterdir())):
                model_source = str(self.ckpt_path)
            else:
                model_source = WAN_VACE_REPO

            weights_exist = bool(self.ckpt_path and self.ckpt_path.exists())

            if self.device in ("cuda", "mps") or weights_exist:
                import torch
                torch_dtype = torch.float16 if self.precision == "fp16" else torch.float32

                _log_ram("WAN LOAD START")
                logger.info(
                    f"[PHASE B] Loading Wan 2.1-VACE-1.3B from '{model_source}' "
                    f"dtype={torch_dtype} device={self.device}"
                )

                self.pipeline = self._load_wan_vace_pipeline(model_source, torch_dtype)

                if self.device == "cuda" and self.pipeline is not None:
                    self._apply_slicing_opts()
                    if not self._using_device_map:
                        self._apply_cpu_offload()

                _log_ram("WAN LOAD COMPLETE")

                # Optional LoRA
                if (not self.lora_loader.loaded_loras
                        and self.checkpoint_mgr.is_model_available("skin_body_lora")):
                    lora_path = self.checkpoint_mgr.get_checkpoint_path("skin_body_lora")
                    self.lora_loader.register_lora(lora_path, scale=0.8, name="skin_body_lora")

                if self.pipeline is not None:
                    self.pipeline = self.lora_loader.apply_loras(
                        self.pipeline, allow_fallback=self.allow_fallback
                    )

                logger.info("[PHASE B] Wan 2.1-VACE-1.3B pipeline ready.")

            else:
                if not self.allow_fallback:
                    raise RuntimeError(
                        f"[PRODUCTION MODE ERROR] Wan 2.1-VACE-1.3B repo missing at {self.ckpt_path}.\n"
                        "Pass --download-weights to download or --allow-fallback for demo mode."
                    )
                logger.warning(
                    f"Wan weights missing at {self.ckpt_path}; "
                    "using synthetic generator (--allow-fallback demo mode)."
                )

        except Exception as e:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"[PRODUCTION MODE ERROR] Failed to load Wan 2.1-VACE: {e}"
                ) from e
            logger.warning(f"Wan VACE init failed ({e}); synthetic fallback active.")

    # ------------------------------------------------------------------
    # Pipeline loading
    # ------------------------------------------------------------------

    def _load_wan_vace_pipeline(self, model_source: str, torch_dtype: Any) -> Any:
        """
        Path 1 (preferred): plain from_pretrained(low_cpu_mem_usage=True) on CPU,
            then enable_model_cpu_offload() -> weights streamed to the GPU per
            component, so the 11 GB UMT5 text encoder never sits on the card at
            the same time as the transformer.
        Path 2: device_map="balanced" (accelerate) when system RAM is tight.
        Path 3: modular component loading (last resort, no diffusion pipeline).
        """
        import torch

        # ── Path 1 ────────────────────────────────────────────────────
        try:
            from diffusers import WanVACEPipeline
            logger.info("[Path 1] WanVACEPipeline.from_pretrained(low_cpu_mem_usage=True) ...")
            pipe = WanVACEPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            self._using_device_map = False
            logger.info("[Path 1] SUCCESS — WanVACEPipeline loaded onto CPU/RAM safely.")
            return pipe
        except Exception as e1:
            logger.info(f"[Path 1] failed: {e1}. Trying device_map='balanced' ...")

        # ── Path 2 ────────────────────────────────────────────────────
        try:
            from diffusers import WanVACEPipeline
            import accelerate  # noqa: F401

            max_memory = {0: T4_GPU_MEMORY_LIMIT, "cpu": T4_CPU_MEMORY_LIMIT}
            logger.info(
                f"[Path 2] WanVACEPipeline.from_pretrained(device_map='balanced', "
                f"max_memory={max_memory}) ..."
            )
            pipe = WanVACEPipeline.from_pretrained(
                model_source,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                device_map="balanced",
                max_memory=max_memory,
            )
            self._using_device_map = True
            logger.info("[Path 2] SUCCESS — device_map='balanced' loaded.")
            return pipe
        except Exception as e2:
            logger.info(f"[Path 2] device_map=balanced failed: {e2}. Trying modular fallback ...")

        # ── Path 3: modular components ───────────────────────────────
        try:
            from transformers import UMT5EncoderModel, AutoTokenizer
            from diffusers import FlowMatchEulerDiscreteScheduler

            logger.info("[Path 3] Loading modular Wan 2.1-VACE components ...")
            text_encoder = UMT5EncoderModel.from_pretrained(
                model_source, subfolder="text_encoder",
                torch_dtype=torch_dtype, low_cpu_mem_usage=True
            )
            tokenizer = AutoTokenizer.from_pretrained(model_source, subfolder="tokenizer")

            try:
                from diffusers import AutoencoderKLWan
                vae = AutoencoderKLWan.from_pretrained(
                    model_source, subfolder="vae",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )
            except Exception:
                from diffusers import AutoencoderKL
                vae = AutoencoderKL.from_pretrained(
                    model_source, subfolder="vae",
                    torch_dtype=torch_dtype, low_cpu_mem_usage=True
                )

            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                model_source, subfolder="scheduler"
            )

            from diffusers import WanTransformer3DModel
            transformer = WanTransformer3DModel.from_pretrained(
                model_source, subfolder="transformer",
                torch_dtype=torch_dtype, low_cpu_mem_usage=True
            )

            class _WanContainer:
                """Minimal stand-in: owns the components but CANNOT generate."""

                is_modular_container = True

                def __init__(self, transformer, vae, text_encoder, tokenizer, scheduler):
                    self.transformer = transformer
                    self.vae = vae
                    self.text_encoder = text_encoder
                    self.tokenizer = tokenizer
                    self.scheduler = scheduler
                    self.device = "cpu"

                def to(self, device):
                    self.device = device
                    self.transformer.to(device)
                    self.vae.to(device)
                    self.text_encoder.to(device)
                    return self

                def enable_model_cpu_offload(self):
                    pass

                def enable_sequential_cpu_offload(self):
                    pass

                def enable_attention_slicing(self, _=1):
                    pass

            self._using_device_map = False
            container = _WanContainer(transformer, vae, text_encoder, tokenizer, scheduler)
            logger.warning(
                "[Path 3] Only modular components could be loaded — this container cannot "
                "run diffusion. Inpainting will raise unless --allow-fallback is set."
            )
            return container

        except Exception as e4:
            raise RuntimeError(f"All Wan VACE loading paths failed: {e4}") from e4

    # ------------------------------------------------------------------
    # Memory optimisation helpers
    # ------------------------------------------------------------------

    def _apply_slicing_opts(self):
        """
        VAE slicing/tiling keep peak activation memory low and are cheap.
        Attention slicing is only applied on small cards (<=10 GB) because it
        serialises attention heads and makes each step several times slower.
        """
        pipe = self.pipeline

        opts = [("enable_vae_slicing", ()), ("enable_vae_tiling", ())]
        if 0 < self.vram_gb <= 10.0:
            opts.insert(0, ("enable_attention_slicing", (1,)))

        for method, args in opts:
            if hasattr(pipe, method):
                try:
                    getattr(pipe, method)(*args)
                    logger.info(f"Applied: {method}()")
                except Exception as e:
                    logger.debug(f"{method} skipped: {e}")

    def _apply_cpu_offload(self):
        """Apply CPU offload hooks (only when device_map was NOT used)."""
        pipe = self.pipeline
        if hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
                logger.info("Applied: enable_model_cpu_offload()")
                return
            except Exception as e:
                logger.warning(f"enable_model_cpu_offload failed: {e}")
        if hasattr(pipe, "enable_sequential_cpu_offload"):
            try:
                pipe.enable_sequential_cpu_offload()
                logger.info("Applied: enable_sequential_cpu_offload()")
            except Exception as e:
                logger.warning(f"enable_sequential_cpu_offload failed: {e}")

    # Keep old name as alias for backward compat
    def _apply_memory_opts(self):
        self._apply_slicing_opts()
        self._apply_cpu_offload()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def inpaint_single_frame(
        self,
        image_rgb: np.ndarray,
        mask_binary: np.ndarray,
        alpha_mask: Optional[np.ndarray] = None,
        prompt: str = DEFAULT_PROMPT,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = 42,
    ) -> np.ndarray:
        """
        Inpaint ONE still frame. Returns an RGB uint8 frame with the ORIGINAL
        resolution and dtype of `image_rgb`.
        """
        import cv2

        h, w = image_rgb.shape[:2]
        steps = int(num_inference_steps or self.num_inference_steps)
        cfg = float(guidance_scale if guidance_scale is not None else self.guidance_scale)

        # Nothing to inpaint: skip diffusion entirely (was a full 25-step call).
        if not bool(np.any(mask_binary > 0)):
            return image_rgb

        if self.pipeline is None:
            return self._synthetic_inpaint(image_rgb, mask_binary, alpha_mask, seed)

        try:
            import torch
            from PIL import Image

            # 1. 16-aligned, aspect-preserving working resolution
            work_h, work_w = fit_working_size(h, w, self.max_pixels)

            if (work_h, work_w) != (h, w):
                work_img = cv2.resize(image_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
                work_mask = cv2.resize(mask_binary, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
            else:
                work_img = image_rgb
                work_mask = mask_binary

            pil_img = Image.fromarray(work_img)
            # WanVACE: WHITE / 255 = region to GENERATE, BLACK = conditioning
            # (uint8 2D array -> Pillow infers "L" mode automatically)
            pil_mask = Image.fromarray(((work_mask > 127).astype(np.uint8) * 255))

            gen_device = "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
            generator = (
                torch.Generator(device=gen_device).manual_seed(int(seed))
                if seed is not None else None
            )

            logger.info(
                f"[WAN INFER] {w}x{h} -> {work_w}x{work_h} | num_frames=1 | "
                f"steps={steps} | cfg={cfg}"
            )
            _log_ram("WAN INFER START")

            if callable(self.pipeline):
                raw = self._call_wan_vace_pipeline(
                    pil_img, pil_mask, prompt, negative_prompt,
                    steps, cfg, generator, work_h, work_w,
                )
            else:
                raw = self._run_modular_wan_vace(image_rgb, mask_binary, steps)

            _log_ram("WAN INFER DONE")

            if raw is None:
                raise RuntimeError("Wan pipeline returned no frames")

            # 2. Back to the original frame geometry
            if raw.shape[:2] != (h, w):
                raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LANCZOS4)

            # 2b. Match generated skin tone/contrast to the surrounding skin,
            #     then re-sharpen: this is what removes the "pasted patch" look.
            raw = self._match_skin_tone(raw, image_rgb, mask_binary)
            raw = self._unsharp(raw)

            # 3. Alpha-blend so protected pixels are byte-identical
            if alpha_mask is not None:
                a3 = np.expand_dims(alpha_mask, -1).astype(np.float32)
                blended = (
                    raw.astype(np.float32) * a3
                    + image_rgb.astype(np.float32) * (1.0 - a3)
                )
                out = np.clip(blended, 0, 255).astype(np.uint8)
            else:
                out = raw

            return out

        except Exception as e:
            logger.error(f"Wan VACE inference failed: {e}")
            if not self.allow_fallback:
                raise
            return self._synthetic_inpaint(image_rgb, mask_binary, alpha_mask, seed)

    # ------------------------------------------------------------------
    # Pipeline invocation
    # ------------------------------------------------------------------

    def _accepted_call_kwargs(self) -> Optional[set]:
        """Inspect the pipeline signature once so we never send bad kwargs."""
        if self._accepted_kwargs is not None:
            return self._accepted_kwargs or None
        try:
            sig = inspect.signature(self.pipeline.__call__)
            if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                self._accepted_kwargs = set()  # empty = accept everything
                return None
            self._accepted_kwargs = set(sig.parameters)
            return self._accepted_kwargs
        except (TypeError, ValueError, AttributeError):
            self._accepted_kwargs = set()
            return None

    def _filter_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        accepted = self._accepted_call_kwargs()
        if not accepted:  # accepts **kwargs
            return kwargs
        dropped = [k for k in kwargs if k not in accepted]
        if dropped:
            logger.debug(f"Dropping unsupported pipeline kwargs: {dropped}")
        return {k: v for k, v in kwargs.items() if k in accepted}

    def _call_wan_vace_pipeline(
        self,
        pil_img: Any,
        pil_mask: Any,
        prompt: str,
        negative_prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        generator: Any,
        height: int,
        width: int,
    ) -> np.ndarray:
        """
        Call WanVACEPipeline with the CORRECT video-API signature:

            video=[frame], mask=[mask], height, width, num_frames

        `num_frames` MUST be given (diffusers defaults to 81) and MUST equal
        len(video) so conditioning latents and generated latents line up.
        `height`/`width` MUST be divisible by 16.
        """
        import torch

        num_frames = 1  # exactly one frame in `video` -> generate exactly one frame

        base_kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            video=[pil_img],
            mask=[pil_mask],
            height=int(height),
            width=int(width),
            num_frames=num_frames,
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
            output_type="np",
        )
        kwargs = self._filter_kwargs(base_kwargs)

        with torch.inference_mode():
            try:
                out = self.pipeline(**kwargs)
            except TypeError as e:
                # Very old / different Wan inpaint API -> try the image style call
                logger.info(f"video+mask call rejected ({e}); retrying image/mask_image API ...")
                img_kwargs = dict(
                    image=pil_img,
                    mask_image=pil_mask,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    height=int(height),
                    width=int(width),
                    num_inference_steps=int(num_inference_steps),
                    guidance_scale=float(guidance_scale),
                    generator=generator,
                    output_type="np",
                )
                out = self.pipeline(**self._filter_kwargs(img_kwargs))

        return self._extract_frame(out)

    @staticmethod
    def _extract_frame(pipeline_output: Any) -> np.ndarray:
        """
        Extract the first frame as a uint8 HxWx3 array from a Wan output object.
        Handles .frames (video) and .images (image pipeline), with any nesting
        of batch / frame dimensions (lists, or np arrays of ndim 3..5).
        """
        if hasattr(pipeline_output, "frames"):
            data = pipeline_output.frames
        elif hasattr(pipeline_output, "images"):
            data = pipeline_output.images
        else:
            raise ValueError(f"Unknown pipeline output type: {type(pipeline_output)}")

        # Unwrap python containers
        while isinstance(data, (list, tuple)):
            if len(data) == 0:
                raise ValueError("Pipeline returned an empty frame list")
            data = data[0]

        arr = np.asarray(data)

        # Squeeze leading batch/frame dims down to HxWxC
        while arr.ndim > 3:
            arr = arr[0]

        # Normalise float [0,1] -> uint8
        if arr.dtype != np.uint8:
            if arr.size and float(arr.max()) <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255)
            arr = arr.astype(np.uint8)

        if arr.ndim == 2:  # grayscale
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]

        return arr

    @staticmethod
    def _match_skin_tone(
        generated: np.ndarray,
        original: np.ndarray,
        mask_binary: np.ndarray,
        strength: float = 0.75,
        ring_px: int = 24,
    ) -> np.ndarray:
        """
        Match the colour statistics of the generated region to the ring of real
        skin around the mask (per channel mean + clipped std gain).
        Removes the brightness/saturation seam of a "pasted" patch.
        """
        import cv2

        if generated.shape != original.shape:
            return generated

        m = (mask_binary > 127).astype(np.uint8)
        if int(m.sum()) < 64:
            return generated

        kernel = np.ones((ring_px * 2 + 1, ring_px * 2 + 1), np.uint8)
        ring = cv2.dilate(m, kernel) - m

        ring_px_vals = original[ring > 0]
        gen_px_vals = generated[m > 0]
        if ring_px_vals.size < 30 or gen_px_vals.size < 30:
            return generated

        out = generated.astype(np.float32)
        for c in range(3):
            ref = ring_px_vals[:, c].astype(np.float32)
            gen = gen_px_vals[:, c].astype(np.float32)
            mu_r, sd_r = float(ref.mean()), float(ref.std()) + 1e-6
            mu_g, sd_g = float(gen.mean()), float(gen.std()) + 1e-6
            gain = float(np.clip(sd_r / sd_g, 0.75, 1.35))
            matched = (out[..., c] - mu_g) * gain + mu_r
            out[..., c] = np.where(m > 0, out[..., c] * (1.0 - strength) + matched * strength, out[..., c])

        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _unsharp(image: np.ndarray, amount: float = 0.45, sigma: float = 1.2) -> np.ndarray:
        """Light unsharp mask so regenerated skin is not soft/blurry."""
        import cv2

        blur = cv2.GaussianBlur(image, (0, 0), sigma)
        sharp = image.astype(np.float32) + amount * (image.astype(np.float32) - blur.astype(np.float32))
        return np.clip(sharp, 0, 255).astype(np.uint8)

    def _synthetic_inpaint(
        self,
        image_rgb: np.ndarray,
        mask_binary: np.ndarray,
        alpha_mask: Optional[np.ndarray],
        seed: Optional[int],
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        out = image_rgb.copy()
        if not np.any(mask_binary > 0):
            return out

        skin_color = np.array([215, 170, 145], dtype=np.float32)
        rng = np.random.default_rng(seed if seed is not None else 42)
        noise = rng.normal(0, 6, (h, w, 3))
        skin_tex = np.clip(skin_color + noise, 0, 255).astype(np.uint8)

        if alpha_mask is not None:
            a3 = np.expand_dims(alpha_mask, -1)
            blended = (
                skin_tex.astype(np.float32) * a3
                + image_rgb.astype(np.float32) * (1.0 - a3)
            )
            out = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            out[mask_binary > 0] = skin_tex[mask_binary > 0]

        return out

    def _run_modular_wan_vace(
        self, image_rgb: np.ndarray, mask_binary: np.ndarray, steps: int
    ) -> np.ndarray:
        """The modular container cannot denoise. Never fake output silently."""
        if not self.allow_fallback:
            raise RuntimeError(
                "Wan VACE fell back to modular components only (no WanVACEPipeline). "
                "Cannot run diffusion inpainting. Install diffusers>=0.35.0 or pass "
                "--allow-fallback for synthetic output."
            )
        logger.warning("Modular Wan container active — returning synthetic skin patch (fallback mode).")
        return self._synthetic_inpaint(image_rgb, mask_binary, None, 42)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def release(self):
        """Free the pipeline and VRAM (called between phase B and C)."""
        self.pipeline = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
