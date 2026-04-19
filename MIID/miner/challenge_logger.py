"""
Challenge logger for MIID miner dashboard.

Stores one consolidated JSON file per challenge in /root/MIID-subnet/challenge_logs/.
Thumbnails saved to challenge_logs/images/.

All public functions are wrapped in try/except so logging never crashes the miner.
"""

import io
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

CHALLENGES_DIR = Path("/root/MIID-subnet/challenge_logs")
IMAGES_DIR = CHALLENGES_DIR / "images"

# In-memory cache: challenge_id -> filepath (avoids repeated directory scans)
_challenge_files: Dict[str, str] = {}


def _ensure_dirs():
    CHALLENGES_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def _get_challenge_path(challenge_id: str) -> Path:
    """Get or create the JSON file path for a challenge."""
    if challenge_id in _challenge_files:
        p = Path(_challenge_files[challenge_id])
        if p.exists():
            return p

    _ensure_dirs()
    safe_id = challenge_id.replace("/", "_").replace(":", "_")[:60]
    for f in sorted(CHALLENGES_DIR.glob("*.json"), reverse=True):
        if safe_id in f.name:
            _challenge_files[challenge_id] = str(f)
            return f

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = CHALLENGES_DIR / f"{timestamp}_{safe_id}.json"
    _challenge_files[challenge_id] = str(filepath)
    return filepath


def _read_challenge(challenge_id: str) -> dict:
    """Read existing challenge data or return empty structure."""
    path = _get_challenge_path(challenge_id)
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {
        "challenge_id": challenge_id,
        "timestamp": datetime.now().isoformat(),
        "identities_received": [],
        "image_challenge": None,
        "name_responses": [],
        "address_responses": [],
        "image_responses": [],
        "seed_image_thumbnail": None,
        "summary": None,
    }


def _write_challenge(challenge_id: str, data: dict):
    """Write challenge data to JSON file (atomic via tmp rename)."""
    path = _get_challenge_path(challenge_id)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    os.replace(tmp, str(path))


# =========================================================================
# Public API
# =========================================================================

def log_challenge_received(challenge_id: str, identities_data: list,
                           image_challenge_data: dict = None):
    """Log when a challenge is received from the validator."""
    try:
        _ensure_dirs()
        data = _read_challenge(challenge_id)
        data["timestamp"] = datetime.now().isoformat()

        identities = []
        for ident in (identities_data or []):
            qt = str(ident.get("query_template", ""))[:2000]
            identities.append({
                "seed_name": str(ident.get("seed_name", "unknown")),
                "seed_dob": str(ident.get("seed_dob", "")),
                "seed_address": str(ident.get("seed_address", "")),
                "query_template": qt,
            })
        data["identities_received"] = identities

        if image_challenge_data:
            img_info = {
                "image_filename": str(image_challenge_data.get("image_filename", "unknown")),
                "variation_requests": [],
            }
            for var_req in (image_challenge_data.get("variation_requests") or []):
                vtype = getattr(var_req, "type", None) or (
                    var_req.get("type") if isinstance(var_req, dict) else "unknown"
                )
                vintensity = getattr(var_req, "intensity", None) or (
                    var_req.get("intensity") if isinstance(var_req, dict) else "unknown"
                )
                vdesc = getattr(var_req, "description", None) or (
                    var_req.get("description") if isinstance(var_req, dict) else ""
                )
                img_info["variation_requests"].append({
                    "type": str(vtype),
                    "intensity": str(vintensity),
                    "description": str(vdesc or "")[:200],
                })
            data["image_challenge"] = img_info

        _write_challenge(challenge_id, data)
    except Exception as e:
        logger.warning(f"[challenge_logger] log_challenge_received failed: {e}")


def log_name_response(challenge_id: str, seed_name: str, llm_raw_response: str,
                      parsed_variations: list, expected_count: int = None,
                      dob_variations: list = None):
    """Log name variations generated for one identity (including LLM raw output)."""
    try:
        data = _read_challenge(challenge_id)
        entry = {
            "seed_name": str(seed_name),
            "llm_raw_response": str(llm_raw_response or "")[:3000],
            "parsed_variations": [str(v) for v in (parsed_variations or [])],
            "expected_count": expected_count,
            "actual_count": len(parsed_variations or []),
            "timestamp": datetime.now().isoformat(),
        }
        if dob_variations is not None:
            entry["dob_variations"] = [str(v) for v in dob_variations]
        data["name_responses"].append(entry)
        _write_challenge(challenge_id, data)
    except Exception as e:
        logger.warning(f"[challenge_logger] log_name_response failed: {e}")


def log_address_response(challenge_id: str, seed_name: str, seed_address: str,
                         generated_addresses: list):
    """Log address variations generated for one identity."""
    try:
        data = _read_challenge(challenge_id)
        data["address_responses"].append({
            "seed_name": str(seed_name),
            "seed_address": str(seed_address),
            "generated_addresses": [str(a) for a in (generated_addresses or [])],
            "count": len(generated_addresses or []),
            "timestamp": datetime.now().isoformat(),
        })
        _write_challenge(challenge_id, data)
    except Exception as e:
        logger.warning(f"[challenge_logger] log_address_response failed: {e}")


def log_image_response(challenge_id: str, variation_type: str, intensity: str,
                       ada_face_score: float = None, success: bool = True,
                       error_msg: str = None, image_data: bytes = None,
                       is_seed: bool = False):
    """Log an image variation result. Optionally save a 300x300 thumbnail."""
    try:
        thumbnail_path = None
        if image_data:
            try:
                from PIL import Image
                img = Image.open(io.BytesIO(image_data))
                img.thumbnail((300, 300))
                _ensure_dirs()
                safe_cid = challenge_id.replace("/", "_").replace(":", "_")[:40]
                if is_seed:
                    thumb_name = f"{safe_cid}_seed.jpg"
                else:
                    thumb_name = f"{safe_cid}_{variation_type}_{intensity}.jpg"
                img.save(str(IMAGES_DIR / thumb_name), "JPEG", quality=85)
                thumbnail_path = thumb_name
            except Exception:
                pass

        data = _read_challenge(challenge_id)
        if is_seed:
            data["seed_image_thumbnail"] = thumbnail_path
        else:
            data["image_responses"].append({
                "variation_type": str(variation_type),
                "intensity": str(intensity),
                "ada_face_score": round(float(ada_face_score), 4) if ada_face_score is not None else None,
                "success": success,
                "error": str(error_msg)[:500] if error_msg else None,
                "thumbnail_path": thumbnail_path,
                "timestamp": datetime.now().isoformat(),
            })
        _write_challenge(challenge_id, data)
    except Exception as e:
        logger.warning(f"[challenge_logger] log_image_response failed: {e}")


def log_challenge_summary(challenge_id: str, total_identities: int,
                          identities_processed: int, total_images_requested: int,
                          images_submitted: int, elapsed_seconds: float):
    """Log the final summary for a challenge."""
    try:
        data = _read_challenge(challenge_id)
        data["summary"] = {
            "total_identities": total_identities,
            "identities_processed": identities_processed,
            "total_images_requested": total_images_requested,
            "images_submitted": images_submitted,
            "elapsed_seconds": round(elapsed_seconds, 1),
            "timestamp": datetime.now().isoformat(),
        }
        _write_challenge(challenge_id, data)
    except Exception as e:
        logger.warning(f"[challenge_logger] log_challenge_summary failed: {e}")


# =========================================================================
# Backward-compatible aliases (keep old callers working)
# =========================================================================

def log_name_variations(challenge_id, seed_name, variations,
                        expected_count=None, quality_scores=None):
    log_name_response(challenge_id, seed_name, "", variations, expected_count)


def log_image_variation(challenge_id, variation_type, intensity,
                        ada_face_score=None, s3_url=None, success=True,
                        error=None, image_bytes=None):
    log_image_response(challenge_id, variation_type, intensity, ada_face_score,
                       success, error, image_bytes)


def log_challenge_response(challenge_id, total_names, total_images,
                           names_success, images_success, elapsed_seconds):
    log_challenge_summary(challenge_id, total_names, names_success,
                          total_images, images_success, elapsed_seconds)


# =========================================================================
# Reader for dashboard
# =========================================================================

def get_all_challenges() -> list:
    """Return all challenges sorted by timestamp descending (most recent first)."""
    _ensure_dirs()
    challenges = []
    for filepath in sorted(CHALLENGES_DIR.glob("*.json"), reverse=True):
        try:
            with open(filepath) as f:
                data = json.load(f)
            if "challenge_id" in data:
                data["_filepath"] = str(filepath)
                challenges.append(data)
        except (json.JSONDecodeError, IOError):
            continue
    return challenges[:50]


def delete_challenge(filepath: str):
    """Delete a challenge JSON file and its associated thumbnails."""
    try:
        p = Path(filepath)
        if not p.exists() or not str(p).startswith(str(CHALLENGES_DIR)):
            return False
        # Read challenge to find thumbnail files to clean up
        try:
            with open(p) as f:
                data = json.load(f)
            # Delete seed thumbnail
            seed_thumb = data.get("seed_image_thumbnail")
            if seed_thumb:
                t = IMAGES_DIR / seed_thumb
                if t.exists():
                    t.unlink()
            # Delete variation thumbnails
            for img in data.get("image_responses", []):
                thumb = img.get("thumbnail_path")
                if thumb:
                    t = IMAGES_DIR / thumb
                    if t.exists():
                        t.unlink()
        except Exception:
            pass
        p.unlink()
        # Clear from cache
        cid = data.get("challenge_id") if 'data' in dir() else None
        if cid and cid in _challenge_files:
            del _challenge_files[cid]
        return True
    except Exception as e:
        logger.warning(f"[challenge_logger] delete_challenge failed: {e}")
        return False
