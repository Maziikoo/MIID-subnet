# MIID/miner/image_generator.py
#
# Phase 4: Image variation generator for miners.
# Uses model-based generation from generate_variations.py.
# See MIID.miner.generate_variations module docstring for setup.

import base64
import hashlib
import io
import logging

import bittensor as bt
import cv2
import numpy as np
from typing import List, Dict
from PIL import Image

from MIID.miner.generate_variations import generate_variations as generate_variations_backend
from MIID.miner.generate_variations import get_selected_model_info
from MIID.miner.ada_face_compare import validate_single_variation

logger = logging.getLogger(__name__)


def decode_base_image(base64_image: str) -> Image.Image:
    """Decode a Base64 encoded image to a PIL Image.

    Args:
        base64_image: Base64 encoded image string

    Returns:
        PIL Image object
    """
    image_bytes = base64.b64decode(base64_image)
    return Image.open(io.BytesIO(image_bytes))


def encode_image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
    """Encode a PIL Image to bytes.

    Args:
        image: PIL Image object
        format: Image format (PNG, JPEG, etc.)

    Returns:
        Image as bytes
    """
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def calculate_image_hash(image_bytes: bytes) -> str:
    """Calculate SHA256 hash of image bytes.

    Args:
        image_bytes: Raw image bytes

    Returns:
        SHA256 hash as hex string
    """
    return hashlib.sha256(image_bytes).hexdigest()


def _detect_face_bbox(pil_image: Image.Image):
    """Detect face bounding box using MTCNN (from AdaFace module).

    Returns (x1, y1, x2, y2) or None if no face detected.
    """
    try:
        from MIID.miner.ada_face_compare import align

        # MTCNN expects PIL Image in RGB
        rgb = pil_image.convert("RGB")
        bboxes, landmarks = align.mtcnn_model.detect_faces(
            rgb,
            align.mtcnn_model.min_face_size,
            align.mtcnn_model.thresholds,
            align.mtcnn_model.nms_thresholds,
            align.mtcnn_model.factor,
        )

        if bboxes is None or len(bboxes) == 0:
            return None

        # Take the first (most confident) face
        best = bboxes[0]
        x1, y1, x2, y2 = int(best[0]), int(best[1]), int(best[2]), int(best[3])

        # Clamp to image bounds
        w, h = pil_image.size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        return (x1, y1, x2, y2)
    except Exception as e:
        logger.debug(f"Face detection failed: {e}")
        return None


def paste_face_back(
    original: Image.Image,
    variation: Image.Image,
    expand_ratio: float = 0.35,
    blur_radius: int = 25,
) -> Image.Image:
    """Paste the original face region back onto a FLUX-generated variation.

    This preserves the face identity pixel-perfectly while keeping the
    generated background/lighting changes. Uses a soft feathered mask
    for seamless blending.

    Args:
        original: Original seed image (PIL Image).
        variation: FLUX-generated variation (PIL Image).
        expand_ratio: How much to expand the face bbox (0.35 = 35% padding).
        blur_radius: Gaussian blur radius for the feathered mask edge.

    Returns:
        Composited PIL Image with original face on variation background.
    """
    bbox = _detect_face_bbox(original)
    if bbox is None:
        logger.warning("paste_face_back: no face detected, returning variation as-is")
        return variation

    x1, y1, x2, y2 = bbox
    w, h = original.size

    # Expand bbox to include hair/ears/neck
    bw, bh = x2 - x1, y2 - y1
    ex = int(bw * expand_ratio)
    ey = int(bh * expand_ratio)
    # Expand more upward (for hair) and less downward (neck is OK to change)
    x1e = max(0, x1 - ex)
    y1e = max(0, y1 - int(ey * 1.3))  # more room for hair
    x2e = min(w, x2 + ex)
    y2e = min(h, y2 + int(ey * 0.6))

    # Resize variation to match original if needed
    if variation.size != original.size:
        variation = variation.resize(original.size, Image.LANCZOS)

    # Create soft elliptical mask
    mask = np.zeros((h, w), dtype=np.float32)
    center_x = (x1e + x2e) // 2
    center_y = (y1e + y2e) // 2
    axes_x = (x2e - x1e) // 2
    axes_y = (y2e - y1e) // 2
    cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 1.0, -1)

    # Feather the edges with Gaussian blur
    mask = cv2.GaussianBlur(mask, (blur_radius * 2 + 1, blur_radius * 2 + 1), 0)

    # Composite: face from original, background from variation
    orig_np = np.array(original).astype(np.float32)
    var_np = np.array(variation).astype(np.float32)
    mask_3ch = mask[:, :, np.newaxis]

    result = orig_np * mask_3ch + var_np * (1.0 - mask_3ch)
    result = np.clip(result, 0, 255).astype(np.uint8)

    return Image.fromarray(result)


# Face paste-back disabled — causes visible white halo artifact
# TODO: fix blending (use seamless clone or better mask feathering)
_PASTEBACK_TYPES = set()  # was {"background_edit", "lighting_edit"}


def generate_variations(
    base_image: Image.Image,
    variation_requests: List,
) -> List[Dict]:
    """Generate image variations from a base image (see generate_variations.py).

    Flow: validator sends image_request with variation_requests (each has type + intensity)
    -> miner passes base_image + variation_requests here -> selected model gets base image and
    the correct prompt per request (type + intensity from IMAGE_VARIATION_PROMPTS)
    -> one variation image per request. We add image_bytes and image_hash for S3/submission.

    Args:
        base_image: PIL Image of the base face (decoded from image_request.base_image).
        variation_requests: List of validator variation requests; each has .type and .intensity
            (e.g. protocol.VariationRequest, or dict with "type"/"intensity").
            Order is preserved: first request -> first result.

    Returns:
        List of dicts, each containing:
            - image: PIL Image object
            - variation_type: str - which type this is (matches request order)
            - image_bytes: bytes - raw image data
            - image_hash: str - SHA256 hash for verification
    """
    if not variation_requests:
        return []

    model_info = get_selected_model_info()
    bt.logging.info(
        f"Using model: {model_info['key']} ({model_info['model_id']}, "
        f"{model_info['params']})"
    )

    raw_results = generate_variations_backend(
        base_image,
        variation_requests,
    )

    variations = []
    for item in raw_results:
        variation_image = item["image"]
        var_type = item["variation_type"]

        # Apply face paste-back for types that should preserve face identity
        if var_type in _PASTEBACK_TYPES:
            try:
                variation_image = paste_face_back(base_image, variation_image)
                bt.logging.info(f"Applied face paste-back for {var_type}")
            except Exception as e:
                bt.logging.warning(f"Face paste-back failed for {var_type}: {e}")

        image_bytes = encode_image_to_bytes(variation_image)
        image_hash = calculate_image_hash(image_bytes)

        variations.append({
            "image": variation_image,
            "variation_type": var_type,
            "image_bytes": image_bytes,
            "image_hash": image_hash
        })

        bt.logging.debug(
            f"Generated {var_type} variation, hash: {image_hash[:16]}..."
        )

    bt.logging.info(f"Generated {len(variations)} variations")
    return variations


def get_variation_similarity(
    variation: Dict,
    base_image: Image.Image,
) -> float:
    """Get the AdaFace cosine similarity between a variation and the base image.

    Returns:
        Similarity score (0.0-1.0), or 0.0 if face detection fails.
    """
    from MIID.miner.ada_face_compare import compare_faces, _path_from_image
    import tempfile
    base_path, _ = _path_from_image(base_image)
    var_path, _ = _path_from_image(variation["image"])
    results = compare_faces(base_path, [var_path])
    return results.get(var_path) or 0.0


def validate_variation(
    variation: Dict,
    base_image: Image.Image,
    min_similarity: float = 0.45
) -> bool:
    """Validate that a variation maintains face identity using AdaFace.

    Args:
        variation: Variation dict from generate_variations (must have "image" key).
        base_image: Original base image (PIL Image).
        min_similarity: Minimum AdaFace cosine similarity threshold (default 0.45).

    Returns:
        True if variation maintains face identity, False otherwise.
    """
    return validate_single_variation(
        base_image,
        variation["image"],
        min_similarity=min_similarity,
    )
