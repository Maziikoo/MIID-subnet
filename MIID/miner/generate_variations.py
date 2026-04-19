# The MIT License (MIT)
# Copyright © 2025 YANEZ
# MIID miner: Multi-model image variation generation.

"""
This file makes the miner generate image variations.

What this file does:
1. Keeps a list of image models the miner can use.
2. Picks one of the active models at random (or uses the forced model).
3. Loads that model (importing from MIID.miner.models.*).
4. Uses the model to make the requested image variations.
5. Keeps the same return format so the rest of the miner still works.

=============================================================================
Base models (default pool)
=============================================================================

1. ``flux_klein``
   - Model: ``black-forest-labs/FLUX.2-klein-4B``
   - Why: fastest and lightest, good baseline for GPU-constrained setups.

2. ``pulid``
   - Model: PuLID via Nunchaku (falls back to FLUX.1 Kontext)
   - Why: very high identity fidelity without changing background/lighting.
   - Extra packages: ``pip install nunchaku`` (CUDA required for true PuLID).

3. ``pulid_flux2``
   - Model: ``black-forest-labs/FLUX.2-klein-4B`` (PuLID-FLUX2 adapter compatible)
   - Why: strong identity preservation with the FLUX.2 Klein backbone,
     compatible with Fayens PuLID-FLUX2 adapter weights.

=============================================================================
Recommended alternatives (easy to set up)
=============================================================================

4. ``flux_kontext``
   - Model: ``black-forest-labs/FLUX.1-Kontext-dev``
   - Why: best text-guided editing quality with minimal visual drift.
   - Requires ≥24 GB VRAM on GPU.

5. ``qwen``
   - Model: ``Qwen/Qwen-Image-Edit-2511``
   - Why: strong instruction-following image editor from Qwen.
   - Install latest diffusers from source for this model.

=============================================================================
Paid / API model recommendations (not integrated — for future work)
=============================================================================

These models offer excellent quality via paid APIs.  They are not yet
integrated into this file but are recommended for miners who want top-tier
output and are willing to use API credits:

- **Soul**        — high-quality identity-preserving generation
- **Grok Imagination** — xAI's image generation API
- **Seedream**    — ByteDance's SeedreamDiT image model
- **Nonobana**    — advanced image editing model
- **Nonobana2**   — next-gen Nonobana with improved identity preservation

=============================================================================
How model choice works
=============================================================================

1. If ``MIID_MODEL`` is set, this file uses that exact model.
2. If ``MIID_MODEL`` is not set, this file defaults to ``flux_klein``.
3. Set ``MIID_MODEL_RANDOM=1`` to randomly pick from the 3 base models.
4. The chosen model is kept in memory for the session.

=============================================================================
How intensity works
=============================================================================

- ``light`` keeps the new image closer to the original.
- ``medium`` makes a balanced edit.
- ``far`` allows a bigger change.

=============================================================================
Simple setup steps
=============================================================================

1. Create a Hugging Face token.
2. Put it in your environment:
   ``export HF_TOKEN="hf_..."``
3. Install the packages for the model you want to use.

Packages for ``flux_klein`` and ``pulid_flux2``:
- ``pip install diffusers transformers accelerate``

Packages for ``pulid``:
- ``pip install diffusers transformers accelerate``
- For true PuLID: ``pip install nunchaku`` (requires CUDA)
- Without nunchaku, falls back to FLUX.1 Kontext automatically.

Packages for ``flux_kontext``:
- ``pip install diffusers transformers accelerate``

Packages for ``qwen``:
- ``pip install git+https://github.com/huggingface/diffusers``
- ``pip install transformers accelerate torchvision``

=============================================================================
Helpful environment variables
=============================================================================

- ``MIID_MODEL``: force one model, for example ``flux_klein``
- ``FLUX_DEVICE``: choose ``cuda``, ``mps``, or ``cpu``
- ``MIID_MODEL_RANDOM``: set to ``1`` to randomly pick among base models
- ``MIID_INFERENCE_STEPS``: change number of generation steps
- ``MIID_GUIDANCE_SCALE``: change prompt strength
- ``HF_TOKEN``: Hugging Face access token

=============================================================================
Testing individual models
=============================================================================

Each model can be tested standalone from MIID/miner/models/:
    python MIID/miner/models/flux_klein_model.py [seed_image.png]
    python MIID/miner/models/pulid_model.py [seed_image.png]
    python MIID/miner/models/pulid_flux2_model.py [seed_image.png]
    python MIID/miner/models/flux_kontext_model.py [seed_image.png]
    python MIID/miner/models/qwen_model.py [seed_image.png]

This lets you see the output for a given prompt and check if the model works
on your hardware before running the full miner.
"""

import base64
import io
import os
import random
import logging
from typing import List, Dict, Any, Optional, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================


def _resolve_device() -> str:
    """Prefer GPU when available."""
    explicit = os.environ.get("FLUX_DEVICE", "").strip()
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _resolve_device()

NUM_INFERENCE_STEPS = int(os.environ.get("MIID_INFERENCE_STEPS", "20"))

GUIDANCE_SCALE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))

FLUX_SERVER_URL = os.environ.get("FLUX_SERVER_URL", "").strip().rstrip("/")

DEFAULT_INTENSITY = "medium"
MAX_RETRIES = 2
RETRY_DELAY = 3  # seconds

INTENSITY_TO_STRENGTH: Dict[str, float] = {
    "light":  0.35,
    "medium": 0.55,
    "far":    0.75,
}

# Per-type guidance scale tuning for FLUX Kontext.
# Optimized by test_harness.py across 4 cycles (AdaFace-validated):
#   background_light: g=3.0-4.0 -> 0.993 | background_far: g=3.0-4.0 -> 0.976
#   lighting_light: g=3.0-3.5 -> 0.995 | pose_light: g=3.5 -> 0.993
#   screen_replay: g=2.0-2.5 -> 0.954
_GUIDANCE_BY_TYPE = {
    "pose_edit": 3.5,
    "expression_edit": 3.5,
    "lighting_edit": 3.0,
    "background_edit": 3.5,
    "screen_replay": 3.0,
}

# ---------------------------------------------------------------------------
# Optimized prompt templates per variation type and intensity
# FLUX Kontext excels with specific, detailed editing instructions.
# Each prompt preserves identity while making the requested change vivid.
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATES = {
    "pose_edit": {
        "light": [
            "Same person photographed with head tilted about 10 degrees to the {side}. Preserve all facial features exactly. Studio portrait, neutral background.",
            "Slight head turn of 10-15 degrees toward the {side}. Same face, same identity. Professional portrait.",
        ],
        "medium": [
            "Same person with head turned about 20-25 degrees to the {side}. Three-quarter view, both eyes visible. Same facial features preserved. Studio portrait, neutral background.",
            "Head turned 20 degrees to the {side}, showing three-quarter profile. Same person, same face. Professional portrait.",
        ],
        "far": [
            "Same person with head turned about 35-40 degrees to the {side}. Strong three-quarter view. Same facial features and skin tone preserved. Studio portrait, neutral background.",
            "Head rotation of 35 degrees to the {side}. Same person, same identity. Professional portrait, neutral background.",
        ],
    },
    "expression_edit": {
        "light": [
            "Same person with a gentle subtle smile. Slightly raised cheeks. All facial features preserved. Professional portrait, neutral background.",
            "Same person, slight pleasant expression. Same face, same identity. Professional portrait.",
        ],
        "medium": [
            "Same person with a clear {expression}. Same facial features and skin tone. Professional portrait, neutral background.",
            "Same person showing a {expression}. Identity preserved. Professional portrait.",
        ],
        "far": [
            "Same person with a strong {expression}. Visible emotion. Same facial features preserved. Professional portrait, neutral background.",
            "Same person with {expression}. Same identity. Professional portrait.",
        ],
    },
    "lighting_edit": {
        "light": [
            "Same person, same expression. Subtle lighting change: {lighting}. Same face. Professional portrait, neutral background.",
            "Same person with {lighting}. Identity preserved. Professional portrait.",
        ],
        "medium": [
            "Same person, same expression. Directional lighting from the {side} creating soft shadows. Same face preserved. Professional portrait, neutral background.",
            "Same person with {lighting}. Same facial features. Professional portrait.",
        ],
        "far": [
            "Same person, same expression. Dramatic Rembrandt lighting from upper {side}. Strong shadows, high contrast. Same face preserved. Professional portrait, neutral background.",
            "Same person with {lighting}. Same identity. Professional portrait.",
        ],
    },
    "background_edit": {
        "light": [
            "Subtly alter the background: slightly change the color tone to {bg}. Keep the background style and structure similar. Person completely unchanged. Professional portrait.",
            "Minor background adjustment: shift the color palette toward {bg}. Same overall composition. Person's face and appearance identical. Professional portrait.",
        ],
        "medium": [
            "Replace the background with {bg}. Keep the person's face, expression, and appearance completely identical. Natural transition between subject and new background.",
            "Change the background to {bg}. The person remains completely unchanged. Realistic compositing with proper lighting match.",
        ],
        "far": [
            "Dramatically change the background to {bg}. Strong contrast with the original setting. Keep the person's face, expression, and appearance completely identical. Rich environmental detail.",
            "Complete background transformation to {bg}. Entirely different environment. The person remains perfectly unchanged. Cinematic depth of field.",
        ],
    },
    "screen_replay": {
        "standard": [
            "Photograph taken of a {device} displaying this person's face. The photo is taken at a slight angle showing perspective distortion of the screen. Visible moire interference pattern across the face. Bright specular glare reflection on the screen surface. The {device_frame} clearly visible at the edges. Slight color shift and reduced contrast typical of screen capture. Face remains the dominant element and clearly recognizable.",
            "A camera photograph of this portrait displayed on a {device}. Shot from an off-center angle creating keystone distortion. Rainbow moire pattern visible on skin areas. Screen surface has a bright glare hotspot reflection. {device_frame} visible at edges. Colors appear slightly washed out with blue-ish tint. The person's face is large and clearly identifiable.",
            "Real photo of a {device} screen showing this face. Taken at 15-20 degree angle. Visible artifacts: fine moire pixel grid pattern, bright specular glare on screen glass, geometric keystone distortion from viewing angle, slightly reduced contrast and shifted gamma. {device_frame} frames the image. Face clearly dominant and matchable to original.",
        ],
    },
}

_POSE_SIDES = ["left", "right"]
_LIGHT_ADJUSTMENTS = [
    "warmer color temperature with golden tones",
    "cooler color temperature with blue-white tones",
    "brighter overall exposure with soft fill light",
    "slightly dimmer ambient light with softer shadows",
]
_MEDIUM_LIGHTING = [
    "a clear directional light source from the left creating soft shadows on the right cheek",
    "window-style side lighting from the right with gentle shadow gradient",
    "overhead lighting creating subtle shadows under the brow and chin",
]
_FAR_LIGHTING = [
    "single strong spotlight from upper left, deep Rembrandt-style shadows, high contrast",
    "dramatic butterfly lighting from directly above, strong chin shadow, theatrical contrast",
    "low-angle rim lighting from behind with strong edge highlights and deep facial shadows",
]
_MEDIUM_EXPRESSIONS = ["warm natural smile", "calm serious expression", "mildly surprised look", "thoughtful contemplative expression"]
_FAR_EXPRESSIONS = ["open-mouthed laugh with genuine joy", "wide-eyed surprise with raised eyebrows", "concerned furrowed expression"]
_LIGHT_BGS = [
    "gradient from light gray to warm beige",
    "soft blue-gray studio backdrop",
    "subtle warm cream-colored wall",
    "muted pastel studio background",
]
_MEDIUM_BGS = [
    "modern office with glass windows and city view",
    "outdoor park setting with green foliage and natural light",
    "university library with bookshelves in soft focus",
    "bright cafe interior with warm ambient lighting",
]
_FAR_BGS = [
    "bustling urban street with city buildings and pedestrians",
    "lush tropical garden with palm trees and vibrant flowers",
    "mountain landscape with snow-capped peaks at golden hour",
    "modern airport terminal with large windows and travelers",
]
_SCREEN_DEVICES = ["tablet", "laptop screen", "phone", "monitor", "TV screen"]

# Detailed device descriptions for richer screen_replay prompts
_SCREEN_DEVICES_DETAILED = [
    ("smartphone", "phone bezel and frame"),
    ("tablet", "tablet bezel and thick frame"),
    ("laptop screen", "laptop screen frame with keyboard partially visible at bottom"),
    ("desktop monitor", "monitor stand and frame"),
    ("TV screen", "TV frame with living room ambient lighting reflecting on screen"),
]
_SCREEN_ANGLES = [
    "slight angle of about 10 degrees",
    "off-center angle of 15-20 degrees",
    "tilted perspective at roughly 12 degrees",
    "angled view from the right side",
    "angled view from the left side",
]
_SCREEN_GLARE = [
    "bright specular glare reflection",
    "soft diffused glare hotspot",
    "sharp light reflection in the upper corner",
    "wide glare band across the middle",
    "subtle ambient light reflection on the glass",
]

# =============================================================================
# Available models
# =============================================================================

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    # -- Base models (default pool for random selection) --
    "flux_klein": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "type": "flux_klein",
        "params": "4B",
        "license": "FLUX.1 dev non-commercial (commercial available from BFL)",
        "base": True,
        "notes": (
            "Original default. Lightweight, fast inference. "
            "Good baseline for GPU-constrained setups."
        ),
    },
    "pulid": {
        "model_id": "guozinan/PuLID (Nunchaku) / FLUX.1-Kontext-dev (fallback)",
        "type": "pulid",
        "params": "~12B",
        "license": "NeurIPS 2024 (ByteDance) / FLUX dev non-commercial",
        "base": True,
        "notes": (
            "PuLID: Pure and Lightning ID Customization. Very high identity "
            "fidelity. Uses Nunchaku PuLIDFluxPipeline on CUDA; falls back to "
            "FLUX.1 Kontext when Nunchaku is unavailable."
        ),
    },
    "pulid_flux2": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "type": "pulid_flux2",
        "params": "4B",
        "license": "FLUX.1 dev non-commercial",
        "base": True,
        "notes": (
            "FLUX.2 Klein backbone compatible with Fayens PuLID-FLUX2 adapter "
            "weights (pulid_flux2_klein_v1/v2.safetensors). Strong identity "
            "preservation with reduced artifacts."
        ),
    },
    # -- Recommended alternatives --
    "flux_kontext": {
        "model_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "type": "flux_kontext",
        "params": "12B",
        "license": "FLUX.1 dev non-commercial (commercial $999/mo from BFL)",
        "base": False,
        "notes": (
            "Context-aware editing model from Black Forest Labs. Best text-guided "
            "editing quality with minimal visual drift. Requires >= 24 GB VRAM."
        ),
    },
    "qwen": {
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "type": "qwen",
        "params": "~14B",
        "license": "Check Qwen model card",
        "base": False,
        "notes": (
            "Qwen's instruction-based image editor. Strong prompt following. "
            "Requires latest diffusers from source and torchvision."
        ),
    },
}

BASE_MODELS = [k for k, v in AVAILABLE_MODELS.items() if v.get("base")]

# =============================================================================
# Module state
# =============================================================================

_cached_pipeline: Any = None
_cached_model_key: Optional[str] = None

# =============================================================================
# Model selection
# =============================================================================


def _select_model() -> str:
    """Choose the model for this generation round."""

    forced = os.environ.get("MIID_MODEL", "").strip().lower()
    # Default behavior: randomly pick among base models each call.
    random_flag = os.environ.get("MIID_MODEL_RANDOM", "1").strip().lower() in (
        "1", "true", "yes",
    )

    if forced and forced in AVAILABLE_MODELS:
        selected_model = forced
        logger.info("Model forced via MIID_MODEL env var: %s", selected_model)
    elif random_flag:
        selected_model = random.choice(BASE_MODELS)
        logger.info("Randomly selected model for this round: %s", selected_model)
    else:
        selected_model = "flux_klein"
        logger.info(
            "Using default model: %s (override with MIID_MODEL=..., or MIID_MODEL_RANDOM=1)",
            selected_model,
        )

    cfg = AVAILABLE_MODELS[selected_model]
    logger.info(
        "  model_id=%s  params=%s  license=%s",
        cfg["model_id"], cfg["params"], cfg["license"],
    )
    return selected_model


def get_selected_model_info() -> Dict[str, Any]:
    """Return config dict for the currently selected model (after first call)."""
    key = _select_model()
    return {"key": key, **AVAILABLE_MODELS[key]}


# =============================================================================
# HF token helper
# =============================================================================


def _get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or ""
    if not token:
        raise RuntimeError(
            "Missing Hugging Face token.  Set HF_TOKEN or HUGGINGFACE_TOKEN "
            "in your environment, e.g.\n  export HF_TOKEN=\"hf_...\""
        )
    return token


# =============================================================================
# Loaders -- each imports from the corresponding model module.
# Lazy imports keep startup fast and avoid loading unneeded dependencies.
# =============================================================================


def _load_flux_klein() -> Any:
    from .models.flux_klein_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_pulid() -> Any:
    from .models.pulid_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_pulid_flux2() -> Any:
    from .models.pulid_flux2_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_flux_kontext() -> Any:
    from .models.flux_kontext_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_qwen() -> Any:
    from .models.qwen_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


_MODEL_LOADERS: Dict[str, Any] = {
    "flux_klein":   _load_flux_klein,
    "pulid":        _load_pulid,
    "pulid_flux2":  _load_pulid_flux2,
    "flux_kontext": _load_flux_kontext,
    "qwen":         _load_qwen,
}


def _get_pipeline(model_key: str) -> Any:
    """Load the selected model pipeline and reuse it.

    If loading fails, we fall back to ``flux_klein`` so the miner can still run.
    """
    global _cached_pipeline, _cached_model_key

    if _cached_pipeline is not None and _cached_model_key == model_key:
        return _cached_pipeline

    loader = _MODEL_LOADERS.get(model_key)
    if loader is None:
        raise ValueError(
            f"No loader for model '{model_key}'.  "
            f"Available: {list(_MODEL_LOADERS.keys())}"
        )

    logger.info(
        "Loading pipeline: %s (%s) ...",
        model_key, AVAILABLE_MODELS[model_key]["model_id"],
    )

    try:
        _cached_pipeline = loader()
    except Exception as exc:
        if model_key == "flux_klein":
            raise
        logger.warning(
            "Failed to load %s: %s -- falling back to flux_klein", model_key, exc,
        )
        _cached_pipeline = _load_flux_klein()
        _cached_model_key = "flux_klein"
        return _cached_pipeline

    _cached_model_key = model_key
    logger.info("Pipeline ready: %s", model_key)
    return _cached_pipeline


# =============================================================================
# Helper functions for reading the request and building the prompt.
# =============================================================================


def _build_optimized_prompt(var_type, intensity, req):
    """Build an optimized, detailed prompt for FLUX Kontext based on type and intensity."""
    templates = _PROMPT_TEMPLATES.get(var_type, {}).get(intensity)
    if not templates:
        return None

    template = random.choice(templates)

    if var_type == "pose_edit":
        return template.format(side=random.choice(_POSE_SIDES))

    if var_type == "expression_edit":
        if intensity == "medium":
            return template.format(expression=random.choice(_MEDIUM_EXPRESSIONS))
        if intensity == "far":
            return template.format(expression=random.choice(_FAR_EXPRESSIONS))
        return template

    if var_type == "lighting_edit":
        if intensity == "light":
            return template.format(lighting=random.choice(_LIGHT_ADJUSTMENTS))
        if intensity == "medium":
            return template.format(side=random.choice(_POSE_SIDES), lighting=random.choice(_MEDIUM_LIGHTING))
        if intensity == "far":
            return template.format(side=random.choice(_POSE_SIDES), lighting=random.choice(_FAR_LIGHTING))

    if var_type == "background_edit":
        # Include accessory detail from the request if present
        detail = getattr(req, "detail", None) or (req.get("detail") if isinstance(req, dict) else None) or ""
        accessory_part = ""
        if "Additionally, include:" in detail:
            accessory_part = ". " + detail.split("Additionally, include:")[-1].strip()

        if intensity == "light":
            bg = random.choice(_LIGHT_BGS)
        elif intensity == "medium":
            bg = random.choice(_MEDIUM_BGS)
        else:
            bg = random.choice(_FAR_BGS)
        prompt = template.format(bg=bg)
        if accessory_part:
            prompt += f" The person is wearing {accessory_part}"
        return prompt

    if var_type == "screen_replay":
        device_name, device_frame = random.choice(
            _SCREEN_DEVICES_DETAILED
        )
        return template.format(
            device=device_name,
            device_frame=device_frame,
        )

    return None


def _get_type_and_intensity(req: Any) -> Tuple[str, str]:
    """Extract .type and .intensity from a VariationRequest-like object or dict."""
    var_type = getattr(req, "type", None) or (req.get("type") if isinstance(req, dict) else None)
    intensity = getattr(req, "intensity", None) or (req.get("intensity") if isinstance(req, dict) else None)
    if not var_type:
        raise ValueError("variation_requests entry missing type")
    if intensity not in ("light", "medium", "far", "standard"):
        intensity = DEFAULT_INTENSITY
    return (var_type, intensity)


def _get_prompt_from_request(req: Any, var_type: str, intensity: str) -> str:
    """Build generation prompt from protocol fields (description + detail).

    Tries optimized prompt templates first, then falls back to generic
    prompt from request metadata.
    """
    optimized = _build_optimized_prompt(var_type, intensity, req)
    if optimized:
        return optimized
    # Fallback to generic prompt from request metadata
    description = getattr(req, "description", None) or (req.get("description") if isinstance(req, dict) else None) or ""
    detail = getattr(req, "detail", None) or (req.get("detail") if isinstance(req, dict) else None) or ""
    parts = [p.strip() for p in (description, detail) if p and p.strip()]
    if parts:
        return f"Same person, same identity, {', '.join(parts)}. Preserve face identity."
    return f"Same person, same identity, {var_type} variation ({intensity} intensity). Preserve face identity."


# =============================================================================
# Generators -- each imports from the corresponding model module.
# =============================================================================


def _generate_with_flux_klein(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
) -> Image.Image:
    from .models.flux_klein_model import generate
    return generate(
        pipe, base_image, prompt,
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
    )


def _generate_with_pulid(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
) -> Image.Image:
    from .models.pulid_model import generate
    return generate(
        pipe, base_image, prompt,
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
    )


def _generate_with_pulid_flux2(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
) -> Image.Image:
    from .models.pulid_flux2_model import generate
    return generate(
        pipe, base_image, prompt,
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
    )


def _generate_with_flux_kontext(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
) -> Image.Image:
    from .models.flux_kontext_model import generate
    return generate(
        pipe, base_image, prompt,
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
    )


def _generate_with_qwen(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
) -> Image.Image:
    from .models.qwen_model import generate
    return generate(
        pipe, base_image, prompt,
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
    )


_GENERATORS: Dict[str, Any] = {
    "flux_klein":   _generate_with_flux_klein,
    "pulid":        _generate_with_pulid,
    "pulid_flux2":  _generate_with_pulid_flux2,
    "flux_kontext": _generate_with_flux_kontext,
    "qwen":         _generate_with_qwen,
}


# =============================================================================
# Remote Flux server client
# =============================================================================


def _generate_remote(
    base_image: Image.Image,
    prompt: str,
    intensity: str,
    var_type: str = "",
) -> Image.Image:
    """Call the remote FLUX server to generate a variation.

    Retries on 500/502/503/504 and timeouts with exponential backoff — the
    remote server intermittently fails under load and those failures were
    previously dropping whole image variations (Phase 4 score hit).
    """
    import time as _time
    import requests as _requests

    buf = io.BytesIO()
    base_image.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode()

    guidance = _GUIDANCE_BY_TYPE.get(var_type, GUIDANCE_SCALE)
    mult = {"light": 0.92, "medium": 1.0, "far": 1.12}.get(
        intensity, 1.0
    )
    guidance *= mult

    payload = {
        "image_b64": image_b64,
        "prompt": prompt,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": guidance,
    }

    RETRYABLE_STATUS = {500, 502, 503, 504}
    MAX_ATTEMPTS = 3
    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = _requests.post(
                f"{FLUX_SERVER_URL}/generate",
                json=payload,
                timeout=180,
            )
            if resp.status_code in RETRYABLE_STATUS:
                if attempt < MAX_ATTEMPTS:
                    delay = 1.5 * (2 ** (attempt - 1))
                    logger.warning(
                        "Flux %d on attempt %d/%d, retrying in %.1fs",
                        resp.status_code, attempt, MAX_ATTEMPTS, delay,
                    )
                    _time.sleep(delay)
                    continue
            resp.raise_for_status()
            out_b64 = resp.json()["image_b64"]
            return Image.open(io.BytesIO(base64.b64decode(out_b64))).convert("RGB")
        except (_requests.exceptions.Timeout, _requests.exceptions.ConnectionError) as e:
            last_exc = e
            if attempt < MAX_ATTEMPTS:
                delay = 1.5 * (2 ** (attempt - 1))
                logger.warning(
                    "Flux %s on attempt %d/%d, retrying in %.1fs",
                    type(e).__name__, attempt, MAX_ATTEMPTS, delay,
                )
                _time.sleep(delay)
                continue
            raise
    # Exhausted retries with 5xx — surface as HTTPError like before
    resp.raise_for_status()
    raise RuntimeError("unreachable")


# =============================================================================
# Public API
# =============================================================================


def generate_variations(
    base_image: Image.Image,
    variation_requests: List[Any],
) -> List[Dict[str, Any]]:
    """Generate image variations from a base face image.

    When FLUX_SERVER_URL is set, delegates generation to the remote
    GPU server. Otherwise loads a local diffusers pipeline.

    Args:
        base_image: PIL Image of the base face.
        variation_requests: List of validator requests; each has ``.type`` and
            ``.intensity`` (e.g. ``VariationRequest`` or dict).

    Returns:
        List of dicts with ``"image"`` (PIL Image) and ``"variation_type"`` (str).
    """
    if not variation_requests:
        return []

    use_remote = bool(FLUX_SERVER_URL)

    if use_remote:
        logger.info(
            "Generating %d variation(s) via remote FLUX server: %s",
            len(variation_requests), FLUX_SERVER_URL,
        )
    else:
        model_key = _select_model()
        pipe = _get_pipeline(model_key)
        model_type = AVAILABLE_MODELS[model_key]["type"]
        generator = _GENERATORS.get(model_type)

        if generator is None:
            raise RuntimeError(
                f"No generation handler for model type '{model_type}'.  "
                f"Registered types: {list(_GENERATORS.keys())}"
            )

        logger.info(
            "Generating %d variation(s) with %s (%s)",
            len(variation_requests),
            model_key,
            AVAILABLE_MODELS[model_key]["model_id"],
        )

    results: List[Dict[str, Any]] = []

    for req in variation_requests:
        var_type, intensity = _get_type_and_intensity(req)
        prompt = _get_prompt_from_request(req, var_type, intensity)

        try:
            if use_remote:
                gen_image = _generate_remote(
                    base_image, prompt, intensity, var_type
                )
            else:
                gen_image = generator(pipe, base_image, prompt, intensity)
            results.append({
                "image": gen_image,
                "variation_type": var_type,
            })
        except Exception as e:
            logger.warning("Skipping %s(%s): %s", var_type, intensity, e)
            continue

    return results
