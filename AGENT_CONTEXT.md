# MIID Miner — Autonomous Improvement Context

This branch carries the miner's current patched state for the **remote Claude Code agent** scheduled to research score improvements.

## Miner identity
- Netuid: 54 (finney), UID 126
- Wallet: exploit/hotkey1 (sensitive — never touch)
- Baseline score (2026-04-19T19:12): **0.476** (Names 0.526, Address 0.483, DOB 0.943, Completeness 0.94, Post Penalty 3.5%)
- Target: **0.80**

## Lowest sub-scores (ordered by impact, weight × gap to 1.0)
1. **Address API call: 0.455** (weight 0.6) — Nominatim bounding-box > 100 km² for most queries. Biggest lever.
2. **Phonetic Similarity: 0.232** (weight 0.3 × 0.6) — validator uses random Soundex/Metaphone/NYSIIS weights per name.
3. **Orthographic Similarity: 0.410** (same weight path)
4. **Rule Compliance: 0.400** (affects Names path)
5. **Address Regain Match: 0.091** — 9 % of identities fail city/country extraction
6. **Completeness: 0.94** (regression, was 1.00) — investigate why

## Already deployed (confirmed working live)
- `_passes_validator_heuristic` post-filter in `MIID/miner/address_generator.py` — zero heuristic failures per 186 addresses.
- Paris/Lyon/Marseille arrondissement token (e.g. `"6e arrondissement, 75006 Paris, France"`) — empirically confirmed to unlock `display_numbers == original_numbers` filter.
- Fake-postal removal for 15 cities (UAE, Vietnam, Aruba, Macao, North Korea, Palestine…).
- Seed-country spelling preservation (fixes "The Netherlands" and "Korea, North").
- Phon-band targeting in `_adjust_variations_for_distribution` (neurons/miner.py) with `phon_profile="preserve"|"break_one"` — eliminated phon Below variants.
- Flux server 500 retry with exponential backoff.

## Validator score formula (reward.py)
```
Final = (0.3 * Names + 0.1 * DOB + 0.6 * Address) * Completeness * (1 - PostPenalty)
```

Address overall_score per-identity:
- `0.0` if ANY of 9 addresses fails `looks_like_address` OR `validate_address_region`
- Else `0.3` if API fully fails
- Else average of 3 Nominatim scores based on **SUM of ALL result bounding-box areas**:
  - `<100 m²`→1.0, `<1000`→0.9, `<10000`→0.8, `<100000`→0.7, else `0.3`
- Filter: `place_rank >= 20` AND `name in address` AND `display_numbers == original_numbers`

Names distribution quality is computed per query-specified target (e.g. "10 % Light, 30 % Medium, 60 % Far" on phon AND ortho).

## Research mandates for the agent
Use public Nominatim (UA `"location search"`, ≥2s between requests) to empirically validate patterns.

1. **Arrondissement-style patterns in other cities** — probe Tokyo wards (Shibuya-ku), London boroughs, Moscow districts, Berlin Bezirk. Check if OSM display_name inserts numbers we'd miss.
2. **Better resolution for Dubai/Middle East** — current fake-postal removal scores 0; need a format that matches OSM.
3. **Cyrillic name phonetic coverage** — validator's jellyfish algorithms handle Cyrillic poorly. Research alternatives.
4. **Why Completeness dropped from 1.00 to 0.94** — read reward.py completeness formula, trace code paths that could produce `insufficient_addresses` or `duplicate_addresses`.

## How to deliver improvements
Open PRs against `Maziikoo/MIID-subnet` on this `auto-improve` branch. The local auto_monitor.sh cron will fast-forward merge them, refresh autosave, and pm2-restart the miner.

## Do NOT
- Do not ship aggressive refactors. Every change is shipped live to a production miner.
- Do not commit secrets. `CHUTES_API_KEY` and wallet paths must never appear.
- Do not touch `MIID/validator/` — miners aren't validators.
- Do not run code that pings Nominatim more than once per 2 seconds.
