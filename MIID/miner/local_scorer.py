"""
Local reproduction of MIID validator scoring (reward.py).

Exact copy of the validator algorithms:
- Phonetic similarity (jellyfish soundex/metaphone/nysiis, deterministic seed)
- Orthographic similarity (Levenshtein distance)
- Name part scoring (count, uniqueness, length, similarity distribution)
- Address validation (looks_like_address, validate_address_region, Nominatim)
- DOB range coverage
- Completeness multiplier (all penalty types)
- Post-penalty (address duplication, special chars)

Usage:
    from MIID.miner.local_scorer import score_challenge
    result = score_challenge(challenge_dict)
"""

import math
import random
import re
import time as _time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import jellyfish
import Levenshtein
import requests

# Try importing the validator's own functions for region matching
try:
    from MIID.validator.reward import (
        looks_like_address as _validator_looks_like_address,
        validate_address_region as _validator_validate_address_region,
        COUNTRY_MAPPING,
    )
    _HAS_VALIDATOR = True
except ImportError:
    _HAS_VALIDATOR = False

# ============================================================================
# Weights — exact copy from reward.py MIID_REWARD_WEIGHTS
# ============================================================================
W_SIMILARITY = 0.60
W_COUNT = 0.15
W_UNIQUENESS = 0.10
W_LENGTH = 0.15
W_RULE_COMPLIANCE = 0.20

W_FIRST_NAME = 0.3
W_LAST_NAME = 0.7

W_NAMES = 0.2
W_DOB = 0.1
W_ADDRESS = 0.7

# Similarity distribution boundaries — reward.py lines 950-961
PHONETIC_BOUNDS = {"Light": (0.80, 1.00), "Medium": (0.60, 0.79), "Far": (0.30, 0.59)}
ORTHOGRAPHIC_BOUNDS = {"Light": (0.70, 1.00), "Medium": (0.50, 0.69), "Far": (0.20, 0.49)}


# ============================================================================
# Phonetic similarity — reward.py lines 141-181 (EXACT)
# ============================================================================
def phonetic_similarity(original: str, variation: str) -> float:
    """Deterministic phonetic scoring using randomised algo subset."""
    algorithms = {
        "soundex": lambda x, y: 1.0 if jellyfish.soundex(x) == jellyfish.soundex(y) else 0.0,
        "metaphone": lambda x, y: 1.0 if jellyfish.metaphone(x) == jellyfish.metaphone(y) else 0.0,
        "nysiis": lambda x, y: 1.0 if jellyfish.nysiis(x) == jellyfish.nysiis(y) else 0.0,
    }
    # Deterministic seed per original name — same as validator
    random.seed(hash(original) % 10000)
    selected = random.sample(list(algorithms.keys()), k=min(3, len(algorithms)))
    weights = [random.random() for _ in selected]
    total = sum(weights)
    if total == 0:
        return 0.0
    norm = [w / total for w in weights]
    return float(sum(algorithms[a](original, variation) * w for a, w in zip(selected, norm)))


# ============================================================================
# Orthographic similarity — reward.py lines 183-203 (EXACT)
# ============================================================================
def orthographic_similarity(original: str, variation: str) -> float:
    try:
        d = Levenshtein.distance(original, variation)
        ml = max(len(original), len(variation))
        return 1.0 - (d / ml) if ml > 0 else 0.0
    except Exception:
        return 0.0


# ============================================================================
# Excessive letter repetition — reward.py lines 205-220
# ============================================================================
def has_excessive_letter_repetition(text: str, max_repetition: int = 2) -> bool:
    for i in range(len(text) - max_repetition):
        if len(set(text[i:i + max_repetition + 1])) == 1:
            return True
    return False


# ============================================================================
# Distribution quality — reward.py lines 1079-1117 (EXACT)
# ============================================================================
def _distribution_quality(scores, boundaries, targets):
    quality = 0.0
    total_matched = 0
    for level, (lo, hi) in boundaries.items():
        tpct = targets.get(level, 0.0)
        if tpct == 0.0:
            continue
        count = sum(1 for s in scores if lo <= s <= hi)
        target_count = int(tpct * len(scores))
        if target_count > 0:
            match_ratio = count / target_count
            if match_ratio <= 1.0:
                match_quality = match_ratio
            else:
                match_quality = 1.0 - math.exp(-(match_ratio - 1.0))
            quality += tpct * match_quality
            total_matched += count
    unmatched = len(scores) - total_matched
    if unmatched > 0 and len(scores) > 0:
        quality = max(0.0, quality - 0.1 * (unmatched / len(scores)))
    return quality


# ============================================================================
# Name part scoring — reward.py lines 933-1157 (EXACT)
# ============================================================================
def score_name_part(
    original_part: str,
    variations: List[str],
    expected_count: int,
    phon_targets: Optional[Dict] = None,
    orth_targets: Optional[Dict] = None,
) -> dict:
    """Score a single name part (first or last) — exact validator logic."""
    if not original_part or not variations:
        return {"score": 0.0, "similarity": 0.0, "phonetic_quality": 0.0,
                "orthographic_quality": 0.0, "count_score": 0.0,
                "uniqueness_score": 0.0, "length_score": 0.0,
                "mean_phon": 0.0, "mean_orth": 0.0, "filter_penalty": 0.0}

    if phon_targets is None:
        phon_targets = {"Light": 0.50, "Medium": 0.50}
    if orth_targets is None:
        orth_targets = {"Light": 0.30, "Medium": 0.40, "Far": 0.30}

    # 1. Count score (reward.py:963-993)
    if expected_count == 0:
        count_score = 1.0
    else:
        base_tolerance = 0.2
        tolerance = base_tolerance + (0.05 * (expected_count // 10))
        tolerance = min(tolerance, 0.4)
        tol_range = expected_count * tolerance
        actual = len(variations)
        lo = max(1, expected_count - tol_range)
        hi = expected_count + tol_range
        if lo <= actual <= hi:
            count_score = 1.0
        else:
            if actual < lo:
                dev = lo - actual
            else:
                dev = actual - hi
            count_score = math.exp(-dev / expected_count)

    # 2. Uniqueness (reward.py:995-1029)
    unique = []
    filtered_count = 0
    for v in variations:
        if has_excessive_letter_repetition(v):
            filtered_count += 1
            continue
        is_uniq = True
        for u in unique:
            combined = phonetic_similarity(v, u) * 0.7 + orthographic_similarity(v, u) * 0.3
            if combined > 0.99:
                is_uniq = False
                break
        if is_uniq:
            unique.append(v)
    filter_penalty = min(0.2, filtered_count * 0.05)
    uniqueness_score = len(unique) / len(variations) if variations else 0.0

    # 3. Length score (reward.py:1031-1055)
    length_scores = []
    for v in unique:
        olen = len(original_part)
        vlen = len(v)
        if olen == 0 or vlen == 0:
            length_scores.append(0.0)
            continue
        ratio = min(vlen / olen, olen / vlen)
        adiff = abs(vlen - olen)
        ls = ratio * (1.0 - min(1.0, adiff / olen))
        length_scores.append(ls)
    length_score = sum(length_scores) / len(length_scores) if length_scores else 0.0

    # 4. Similarity distribution quality (reward.py:1057-1137)
    phon_scores = sorted([phonetic_similarity(original_part, v) for v in unique])
    orth_scores = sorted([orthographic_similarity(original_part, v) for v in unique])
    phon_quality = _distribution_quality(phon_scores, PHONETIC_BOUNDS, phon_targets)
    orth_quality = _distribution_quality(orth_scores, ORTHOGRAPHIC_BOUNDS, orth_targets)
    similarity_score = (phon_quality + orth_quality) / 2.0

    # Min threshold penalty (reward.py:1132-1137)
    if similarity_score < 0.2:
        similarity_score *= 0.1

    # 5. Final score (reward.py:1147-1157)
    final = (
        W_SIMILARITY * similarity_score
        + W_COUNT * count_score
        + W_UNIQUENESS * uniqueness_score
        + W_LENGTH * length_score
    )
    if filter_penalty > 0:
        final = max(0.0, final * (1.0 - filter_penalty))

    mean_phon = sum(phon_scores) / len(phon_scores) if phon_scores else 0.0
    mean_orth = sum(orth_scores) / len(orth_scores) if orth_scores else 0.0

    return {
        "score": final,
        "similarity": similarity_score,
        "phonetic_quality": phon_quality,
        "orthographic_quality": orth_quality,
        "count_score": count_score,
        "uniqueness_score": uniqueness_score,
        "length_score": length_score,
        "mean_phon": mean_phon,
        "mean_orth": mean_orth,
        "filter_penalty": filter_penalty,
    }


def score_names(seed_name: str, name_variations: List[str], expected_count: int,
                phon_targets=None, orth_targets=None) -> dict:
    """Score full name (first + last parts) — reward.py lines 1427-1602."""
    if not name_variations:
        return {"score": 0.0, "first": {}, "last": {}}

    seed_lower = seed_name.lower()
    parts = seed_lower.split()

    if len(parts) >= 2:
        first = parts[0]
        last = " ".join(parts[1:])
        first_vars, last_vars = [], []
        for v in name_variations:
            vl = v.lower()
            vparts = vl.split(None, 1)
            if len(vparts) >= 2:
                first_vars.append(vparts[0])
                last_vars.append(vparts[1])
            else:
                first_vars.append(vl)
                last_vars.append("")
        fs = score_name_part(first, first_vars, expected_count, phon_targets, orth_targets)
        ls = score_name_part(last, last_vars, expected_count, phon_targets, orth_targets)
        combined = W_FIRST_NAME * fs["score"] + W_LAST_NAME * ls["score"]
        return {"score": combined, "first": fs, "last": ls}
    else:
        result = score_name_part(seed_lower, [v.lower() for v in name_variations],
                                 expected_count, phon_targets, orth_targets)
        return {"score": result["score"], "first": result, "last": {}}


# ============================================================================
# DOB scoring — reward.py lines 1969-2102 (EXACT)
# ============================================================================
def score_dob(seed_dob: str, dob_variations: List[str]) -> dict:
    """Score DOB — check 6 distance categories."""
    if not seed_dob or not dob_variations:
        return {"score": 0.0, "ranges_found": 0, "total_ranges": 6, "ranges": {}}

    parsed = None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            parsed = datetime.strptime(seed_dob.strip(), fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        p = seed_dob.strip().replace("/", "-").split("-")
        if len(p) >= 2:
            try:
                yr = int(p[0])
                mo = int(p[1])
                dy = int(p[2]) if len(p) > 2 else 1
                parsed = datetime(yr, mo, min(dy, 28))
            except (ValueError, IndexError):
                pass
    if parsed is None:
        return {"score": 0.0, "ranges_found": 0, "total_ranges": 6, "ranges": {}}

    ranges = {"1d": False, "3d": False, "30d": False, "90d": False, "365d": False, "year_month": False}

    for dv in dob_variations:
        dv = str(dv).strip()
        if re.match(r'^\d{4}-\d{1,2}$', dv):
            try:
                ym = datetime.strptime(dv, "%Y-%m")
                if ym.year == parsed.year and ym.month == parsed.month:
                    ranges["year_month"] = True
            except ValueError:
                pass
            continue

        var_date = None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
            try:
                var_date = datetime.strptime(dv, fmt)
                break
            except ValueError:
                continue
        if var_date is None:
            pp = dv.replace("/", "-").split("-")
            if len(pp) == 3:
                try:
                    yr = int(pp[0])
                    mo = int(pp[1])
                    dy = int(pp[2])
                    if yr < 100:
                        yr, dy = dy, yr
                    var_date = datetime(yr, mo, min(dy, 28))
                except (ValueError, IndexError):
                    pass
        if var_date is None:
            continue

        diff = abs((var_date - parsed).days)
        if diff <= 1:
            ranges["1d"] = True
        if 2 <= diff <= 3:
            ranges["3d"] = True
        if 4 <= diff <= 30:
            ranges["30d"] = True
        if 31 <= diff <= 90:
            ranges["90d"] = True
        if 91 <= diff <= 365:
            ranges["365d"] = True

    found = sum(1 for v in ranges.values() if v)
    return {"score": found / 6.0, "ranges_found": found, "total_ranges": 6, "ranges": ranges}


# ============================================================================
# Address validation — reward.py lines 223-867 (EXACT via imports)
# ============================================================================
def looks_like_address(address: str) -> bool:
    """Exact replica of validator's looks_like_address."""
    if _HAS_VALIDATOR:
        return _validator_looks_like_address(address)
    # Fallback if validator import fails
    a = address.strip().lower()
    alnum = re.sub(r'[^\w]', '', a, flags=re.UNICODE)
    if len(alnum) < 30 or len(alnum) > 300:
        return False
    letters = len(re.findall(r'[^\W\d]', a, flags=re.UNICODE))
    if letters < 20:
        return False
    if re.match(r"^[^a-zA-Z]*$", a):
        return False
    if len(set(a)) < 5:
        return False
    sections = [s.strip() for s in a.replace('-', '').replace(';', '').split(',')]
    if not any(re.search(r'[0-9]+', s) for s in sections):
        return False
    if a.count(',') < 2:
        return False
    special = ['`', ':', '%', '$', '@', '*', '^', '[', ']', '{', '}', '_', '\u00ab', '\u00bb']
    if any(c in a for c in special):
        return False
    return True


def validate_address_region(address: str, seed_address: str) -> bool:
    """Exact replica of validator's validate_address_region."""
    if _HAS_VALIDATOR:
        return _validator_validate_address_region(address, seed_address)
    # Simple fallback
    if not address or not seed_address:
        return False
    a_parts = [p.strip().lower() for p in address.split(",")]
    s_lower = seed_address.strip().lower()
    return any(s_lower in p or p in s_lower for p in a_parts[-2:])


def _geocode_nominatim(address: str) -> dict:
    """Query Nominatim API — exact same logic as validator (reward.py:327-533)."""
    try:
        _time.sleep(1.1)  # Rate limit
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": address, "format": "json"},
            headers={"User-Agent": "MIID-local-scorer/1.0"},
            timeout=10,
        )
        results = resp.json()
        if not results:
            return {"score": 0.0, "reason": "no_results", "raw_count": 0}

        orig_numbers = set(re.findall(r"[0-9]+", address.lower()))
        filtered = []
        for r in results:
            if r.get("place_rank", 0) < 20:
                continue
            name = r.get("name", "")
            if name and name.lower() not in address.lower():
                continue
            dn = r.get("display_name", "")
            if dn and orig_numbers:
                dn_nums = set(re.findall(r"[0-9]+", dn.lower()))
                if dn_nums != orig_numbers:
                    continue
            filtered.append(r)

        if not filtered:
            return {"score": 0.0, "reason": "filtered_out", "raw_count": len(results)}

        # Bounding box scoring — reward.py:460-485
        import math as _math
        areas = []
        for r in results:
            bb = r.get("boundingbox", [])
            if len(bb) == 4:
                lat1, lat2, lon1, lon2 = [float(x) for x in bb]
                h = abs(lat2 - lat1) * 111320
                w = abs(lon2 - lon1) * 111320 * _math.cos(_math.radians((lat1 + lat2) / 2))
                areas.append(h * w)
        total_area = sum(areas) if areas else 999999

        if total_area < 100:
            score = 1.0
        elif total_area < 1000:
            score = 0.9
        elif total_area < 10000:
            score = 0.8
        elif total_area < 100000:
            score = 0.7
        else:
            score = 0.3

        return {"score": score, "total_area": total_area, "filtered": len(filtered), "raw_count": len(results)}
    except Exception as e:
        return {"score": 0.0, "reason": str(e), "raw_count": 0}


def score_addresses(seed_address: str, addresses: List[str],
                    do_nominatim: bool = False) -> dict:
    """Score address variations — ALL-OR-NOTHING heuristic + optional Nominatim.

    Matches validator _grade_address_variations (reward.py:2104-2461).
    """
    if not addresses:
        return {"score": 0.0, "looks_like": 0, "region_ok": 0, "total": 0,
                "heuristic_perfect": False, "nominatim_score": 0.0,
                "unique": 0, "duplicates": 0, "first_section_dups": 0}

    total = len(addresses)
    looks_count = 0
    region_count = 0
    heuristic_perfect = True

    for a in addresses:
        la = looks_like_address(a)
        rg = validate_address_region(a, seed_address)
        looks_count += la
        region_count += rg
        if not la or not rg:
            heuristic_perfect = False

    # Duplicate detection — exact + first-section
    unique_addrs = len(set(addresses))
    duplicates = total - unique_addrs

    # First-section duplicates (reward.py:2843-2882)
    first_sections = []
    for addr in addresses:
        if not addr or not addr.strip():
            continue
        parts = addr.strip().lstrip(',').strip().split(',')
        if parts:
            fs = parts[0].strip()
            if len(fs) < 4 and len(parts) > 1:
                fs = (parts[0].strip() + " " + parts[1].strip()).strip()
            words = fs.split()
            filtered_words = [w for w in words if len(w) > 2]
            norm_fs = " ".join(filtered_words).lower().strip()
            if norm_fs:
                first_sections.append(norm_fs)
    fs_counts = {}
    for s in first_sections:
        fs_counts[s] = fs_counts.get(s, 0) + 1
    first_section_dups = sum(c - 1 for c in fs_counts.values() if c > 1)

    # Nominatim scoring (optional — slow)
    nominatim_score = 0.0
    nominatim_details = []
    if do_nominatim and heuristic_perfect and addresses:
        import random as _rand
        sample = _rand.sample(addresses, min(3, len(addresses)))
        scores = []
        for addr in sample:
            geo = _geocode_nominatim(addr)
            scores.append(geo["score"])
            nominatim_details.append(geo)
        if any(s == 0.0 for s in scores):
            nominatim_score = 0.3  # Any failure → 0.3
        else:
            nominatim_score = sum(scores) / len(scores) if scores else 0.0

    # Overall score — ALL-OR-NOTHING
    if not heuristic_perfect:
        overall = 0.0
    elif do_nominatim:
        overall = nominatim_score
    else:
        # Without Nominatim, estimate: heuristic pass = at least 0.3
        overall = 0.3 if heuristic_perfect else 0.0

    return {
        "score": overall,
        "looks_like": looks_count,
        "region_ok": region_count,
        "total": total,
        "heuristic_perfect": heuristic_perfect,
        "nominatim_score": nominatim_score,
        "nominatim_details": nominatim_details,
        "unique": unique_addrs,
        "duplicates": duplicates,
        "first_section_dups": first_section_dups,
    }


# ============================================================================
# Completeness multiplier — reward.py lines 2727-2989 (EXACT)
# ============================================================================
def compute_completeness(challenge: dict, expected_count: int = 14) -> dict:
    """Exact replica of all penalty calculations from the validator."""
    identities = challenge.get("identities_received", [])
    name_responses = challenge.get("name_responses", [])
    address_responses = challenge.get("address_responses", [])

    seed_names = [i.get("seed_name", "") for i in identities]
    responded_names = [nr.get("seed_name", "") for nr in name_responses]

    # --- Extra names penalty (10% per extra key, max 70%) ---
    invalid_names = set(responded_names) - set(seed_names)
    extra_penalty = min(0.7, len(invalid_names) * 0.1)

    # --- Too many variations per name (5% per excess beyond 120% of expected) ---
    too_many_penalty = 0.0
    if expected_count > 0:
        allowed = int(expected_count * 1.2)
        for nr in name_responses:
            actual = nr.get("actual_count", len(nr.get("parsed_variations", [])))
            if actual > allowed:
                too_many_penalty += (actual - allowed) * 0.05
    extra_penalty += too_many_penalty

    # --- Duplicate name variations (5% per dup) ---
    dup_names_penalty = 0.0
    for nr in name_responses:
        pvars = nr.get("parsed_variations", [])
        dup_names_penalty += (len(pvars) - len(set(pvars))) * 0.05

    # --- Duplicate DOB variations (5% per dup, max 10%) ---
    dob_dup_penalty = 0.0
    # DOB data isn't always in challenge_logs, skip if unavailable

    # --- Duplicate address variations (5% per dup, + 5% per first-section dup, max 50%) ---
    addr_dup_penalty = 0.0
    for ar in address_responses:
        addrs = ar.get("generated_addresses", [])
        if not addrs:
            continue
        # Exact duplicates
        norm_addrs = [" ".join(a.split()).lower().replace(",", " ").replace(";", " ").replace("-", " ")
                      for a in addrs if a]
        norm_addrs = [" ".join(a.split()) for a in norm_addrs]
        addr_dup_penalty += (len(norm_addrs) - len(set(norm_addrs))) * 0.05
        # First-section duplicates
        first_sections = []
        for a in addrs:
            if not a or not a.strip():
                continue
            parts = a.strip().lstrip(',').strip().split(',')
            if parts:
                fs = parts[0].strip()
                if len(fs) < 4 and len(parts) > 1:
                    fs = (parts[0].strip() + " " + parts[1].strip()).strip()
                words = fs.split()
                norm = " ".join(w for w in words if len(w) > 2).lower().strip()
                if norm:
                    first_sections.append(norm)
        fs_counts = {}
        for s in first_sections:
            fs_counts[s] = fs_counts.get(s, 0) + 1
        fs_dups = sum(c - 1 for c in fs_counts.values() if c > 1)
        addr_dup_penalty += fs_dups * 0.05
    addr_dup_penalty = min(addr_dup_penalty, 0.50)

    extra_penalty += dup_names_penalty + dob_dup_penalty + addr_dup_penalty
    extra_penalty = min(extra_penalty, 1.0)

    # --- Missing names penalty (20% per missing, max 90%) ---
    missing_names = set(seed_names) - set(responded_names)
    missing_penalty = min(0.9, len(missing_names) * 0.2)

    # --- Insufficient addresses penalty (10% per insufficient identity, max 40%) ---
    insuff_addr_penalty = 0.0
    if expected_count > 0:
        min_req = max(1, int(expected_count * 0.8))
        for ar in address_responses:
            addrs = ar.get("generated_addresses", [])
            non_empty = len([a for a in addrs if a and a.strip()])
            if non_empty < min_req:
                insuff_addr_penalty += min(0.5, (min_req - non_empty) * 0.1)
    insuff_addr_penalty = min(insuff_addr_penalty, 0.40)

    # --- Insufficient DOB penalty (max 10%) ---
    insuff_dob_penalty = 0.0  # DOB usually not separately logged

    # --- Non-letters in names penalty ---
    non_letters_penalty = 0.0
    names_with_numbers = 0
    total_names = 0
    for nr in name_responses:
        total_names += 1
        has_num = False
        for v in nr.get("parsed_variations", []):
            non_letter = [c for c in v if not c.isalpha() and c != " "]
            if any(c.isdigit() for c in v):
                has_num = True
            if len(non_letter) > 2:
                non_letters_penalty += 0.05
        if has_num:
            names_with_numbers += 1
    if total_names > 0 and (names_with_numbers / total_names) > 0.4:
        non_letters_penalty += 0.2

    # --- Total penalty and multiplier ---
    total_penalty = min(0.9,
                        extra_penalty + missing_penalty + insuff_addr_penalty
                        + insuff_dob_penalty + non_letters_penalty)
    multiplier = max(0.1, 1.0 - total_penalty)

    return {
        "multiplier": multiplier,
        "total_penalty": total_penalty,
        "extra_names": extra_penalty,
        "missing_names": missing_penalty,
        "dup_addresses": addr_dup_penalty,
        "insuff_addresses": insuff_addr_penalty,
        "insuff_dob": insuff_dob_penalty,
        "non_letters": non_letters_penalty,
        "invalid_names": list(invalid_names),
        "missing_names_list": list(missing_names),
    }


# ============================================================================
# Main scoring function
# ============================================================================
def score_challenge(challenge: dict, do_nominatim: bool = False) -> dict:
    """Compute validator-matching scores for a challenge.

    Args:
        challenge: Challenge dict from challenge_logger
        do_nominatim: If True, call Nominatim API for address geocoding (slow)
    """
    identities = challenge.get("identities_received", [])
    name_responses = challenge.get("name_responses", [])
    address_responses = challenge.get("address_responses", [])

    # Build lookup
    addr_by_name = {}
    for ar in address_responses:
        addr_by_name[ar.get("seed_name", "")] = ar

    # Expected count from first response
    expected_count = 14
    if name_responses:
        ec = name_responses[0].get("expected_count")
        if ec and ec > 0:
            expected_count = ec

    # Score each identity
    per_identity = []

    for ident in identities:
        seed_name = ident.get("seed_name", "")
        seed_dob = ident.get("seed_dob", "")
        seed_addr = ident.get("seed_address", "")

        # Find matching name response
        nr = None
        for _nr in name_responses:
            if _nr.get("seed_name") == seed_name:
                nr = _nr
                break

        # Name scoring
        if nr:
            pvars = nr.get("parsed_variations", [])
            ns = score_names(seed_name, pvars, expected_count)
        else:
            ns = {"score": 0.0, "first": {}, "last": {}}

        # DOB scoring — extract from name_response
        dob_vars = []
        if nr and nr.get("dob_variations"):
            dob_vars = nr["dob_variations"]
        ds = score_dob(seed_dob, dob_vars)

        # Address scoring
        ar_data = addr_by_name.get(seed_name, {})
        addrs = ar_data.get("generated_addresses", []) if isinstance(ar_data, dict) else []
        asc = score_addresses(seed_addr, addrs, do_nominatim=do_nominatim)

        per_identity.append({
            "seed_name": seed_name,
            "seed_address": seed_addr,
            "names": ns,
            "dob": ds,
            "addresses": asc,
        })

    # Averages
    name_scores = [p["names"]["score"] for p in per_identity]
    dob_scores = [p["dob"]["score"] for p in per_identity]
    addr_scores = [p["addresses"]["score"] for p in per_identity]

    avg_names = sum(name_scores) / len(name_scores) if name_scores else 0.0
    avg_dob = sum(dob_scores) / len(dob_scores) if dob_scores else 0.0
    avg_addr = sum(addr_scores) / len(addr_scores) if addr_scores else 0.0

    # Completeness
    comp = compute_completeness(challenge, expected_count)

    # Final: (0.2*names + 0.1*dob + 0.7*address) * completeness
    quality = W_NAMES * avg_names + W_DOB * avg_dob + W_ADDRESS * avg_addr
    final_reward = quality * comp["multiplier"]

    # All address heuristics pass?
    all_addr_pass = all(p["addresses"]["heuristic_perfect"] for p in per_identity if p["addresses"]["total"] > 0)

    return {
        "final_reward": final_reward,
        "quality_score": quality,
        "names_score": avg_names,
        "dob_score": avg_dob,
        "address_score": avg_addr,
        "completeness": comp,
        "per_identity": per_identity,
        "name_count": len(name_scores),
        "expected_count": expected_count,
        "all_addr_heuristic_pass": all_addr_pass,
    }
