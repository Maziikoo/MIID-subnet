"""
Output logger for MIID miner.

Saves challenge data (seed images, variations, scores, name variations,
summaries) to disk for debugging and performance analysis.

All public functions are wrapped in try/except so logging failures
never crash the miner.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("/root/MIID-subnet/miner_outputs")
CHALLENGES_DIR = OUTPUT_DIR / "challenges"


def init_logger():
    """Create base output directories."""
    try:
        CHALLENGES_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.warning(f"[output_logger] init_logger failed: {e}")


def get_challenge_dir(challenge_id: str) -> Path:
    """Create and return the directory for a given challenge."""
    safe_id = challenge_id.replace("/", "_").replace(":", "_")
    challenge_dir = CHALLENGES_DIR / safe_id
    (challenge_dir / "names").mkdir(parents=True, exist_ok=True)
    (challenge_dir / "images").mkdir(parents=True, exist_ok=True)
    return challenge_dir


def save_seed_image(challenge_id: str, image_bytes: bytes, filename: str = "seed.png"):
    """Save the original seed image."""
    try:
        challenge_dir = get_challenge_dir(challenge_id)
        img_path = challenge_dir / "images" / filename
        img_path.write_bytes(image_bytes)
    except Exception as e:
        logger.warning(f"[output_logger] save_seed_image failed: {e}")


def save_variation_image(challenge_id: str, image_bytes: bytes, var_type: str, intensity: str):
    """Save a generated variation image."""
    try:
        challenge_dir = get_challenge_dir(challenge_id)
        filename = f"{var_type}_{intensity}.png"
        img_path = challenge_dir / "images" / filename
        img_path.write_bytes(image_bytes)
    except Exception as e:
        logger.warning(f"[output_logger] save_variation_image failed: {e}")


def save_image_scores(challenge_id: str, scores: list):
    """Save AdaFace scores and metadata for all images in a challenge.

    scores: list of dicts, each with keys like:
        type, intensity, adaface_score, threshold, submitted, retry_used, retry_score
    """
    try:
        challenge_dir = get_challenge_dir(challenge_id)
        scores_path = challenge_dir / "images" / "scores.json"
        with open(scores_path, "w") as f:
            json.dump(scores, f, indent=2)
    except Exception as e:
        logger.warning(f"[output_logger] save_image_scores failed: {e}")


def save_name_variations(challenge_id: str, identity_index: int, data: dict):
    """Save name/address/DOB variations for one identity.

    data should contain: seed_name, name_variations, address_variations,
    dob_variations, timestamp.
    """
    try:
        challenge_dir = get_challenge_dir(challenge_id)
        names_path = challenge_dir / "names" / f"identity_{identity_index:02d}.json"
        with open(names_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"[output_logger] save_name_variations failed: {e}")


def save_challenge_summary(challenge_id: str, summary: dict):
    """Save the overall summary for a challenge."""
    try:
        challenge_dir = get_challenge_dir(challenge_id)
        summary_path = challenge_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"[output_logger] save_challenge_summary failed: {e}")


def update_global_stats(challenge_id: str, scores: list):
    """Update cumulative global statistics."""
    try:
        stats_path = OUTPUT_DIR / "stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
        else:
            stats = {
                "total_challenges": 0,
                "total_submissions": 0,
                "total_skipped": 0,
                "score_history": [],
                "avg_scores_by_type": {},
            }

        stats["total_challenges"] += 1
        for s in scores:
            var_type = s["type"]
            score = s["adaface_score"]
            if s.get("submitted", False):
                stats["total_submissions"] += 1
            else:
                stats["total_skipped"] += 1

            stats["score_history"].append({
                "challenge_id": challenge_id,
                "type": var_type,
                "score": score,
                "submitted": s.get("submitted", False),
                "timestamp": datetime.now().isoformat(),
            })

            if var_type not in stats["avg_scores_by_type"]:
                stats["avg_scores_by_type"][var_type] = {"total": 0, "count": 0}
            stats["avg_scores_by_type"][var_type]["total"] += score
            stats["avg_scores_by_type"][var_type]["count"] += 1

        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
    except Exception as e:
        logger.warning(f"[output_logger] update_global_stats failed: {e}")
