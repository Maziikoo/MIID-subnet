#!/bin/bash
# MIID miner autonomous monitor - runs every 30 min via crontab.
# Keeps the miner online, watches for regressions, rolls back if scoring drops.
#
# Install:
#   chmod +x /root/MIID-subnet/auto_monitor.sh
#   (crontab -l 2>/dev/null; echo "*/30 * * * * /root/MIID-subnet/auto_monitor.sh >/dev/null 2>&1") | crontab -

set -u
LOG=/root/MIID-subnet/auto_improver.log
AUTOSAVE=/root/MIID-subnet/.autosave
REPO=/root/MIID-subnet
TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/root/.local/bin:/root/miniconda3/bin

log() { echo "[$TS] $*" >> "$LOG"; }

log "=== auto_monitor tick ==="

# 1) Keep pm2 miid-miner online
STATUS=$(pm2 jlist 2>/dev/null | python3 -c 'import sys,json
try:
    d = json.load(sys.stdin)
    m = [x for x in d if x["name"] == "miid-miner"]
    print(m[0]["pm2_env"]["status"] if m else "missing")
except Exception:
    print("parse-error")')

if [ "$STATUS" != "online" ]; then
    log "Miner status=$STATUS — restarting"
    pm2 restart miid-miner >/dev/null 2>&1 || pm2 start "$REPO/start_miner.sh" --name miid-miner >/dev/null 2>&1
    sleep 15
    NEW=$(pm2 jlist 2>/dev/null | python3 -c 'import sys,json
try:
    d = json.load(sys.stdin)
    m = [x for x in d if x["name"] == "miid-miner"]
    print(m[0]["pm2_env"]["status"] if m else "missing")
except Exception:
    print("parse-error")')
    log "After restart: status=$NEW"
fi

# 2) Heuristic pass rate on the latest miner output
LATEST=$(ls -td "$REPO"/miner_outputs/challenges/names_run_* 2>/dev/null | head -1)
HEUR_FAIL=0
HEUR_TOTAL=0
if [ -n "$LATEST" ]; then
    # Use the miner's venv so address_generator's imports (bittensor, etc.) resolve
    PYBIN="$REPO/miner_env/bin/python3"
    [ -x "$PYBIN" ] || PYBIN=$(command -v python3)
    RES=$("$PYBIN" - <<EOF 2>/dev/null
import json, glob, sys, re
sys.path.insert(0, '$REPO')
try:
    from MIID.miner.address_generator import _passes_validator_heuristic
except Exception:
    # Inline a minimal mirror of looks_like_address so monitor works even if
    # the module can't import (e.g. venv drift, missing dep).
    FORBID = set('\`:%\$@*^[]{}_«»')
    def _passes_validator_heuristic(addr):
        if not addr: return False
        a = addr.strip().lower()
        w = re.sub(r'[^\w]', '', a, flags=re.UNICODE)
        if not (30 <= len(w) <= 300): return False
        if len(re.findall(r'[^\W\d]', a, flags=re.UNICODE)) < 20: return False
        if re.match(r"^[^a-zA-Z]*\$", a): return False
        if len(set(a)) < 5: return False
        secs = [s.strip() for s in a.replace('-','').replace(';','').split(',')]
        if not any(re.findall(r"[0-9]+", s) for s in secs): return False
        if a.count(",") < 2: return False
        if any(c in a for c in FORBID): return False
        return True
total = fails = 0
for f in glob.glob('$LATEST/names/*.json'):
    try:
        d = json.load(open(f))
        for a in d.get('address_variations', []):
            total += 1
            if not _passes_validator_heuristic(a):
                fails += 1
    except Exception:
        pass
print(f"{total}|{fails}")
EOF
)
    HEUR_TOTAL=$(echo "$RES" | cut -d'|' -f1)
    HEUR_FAIL=$(echo "$RES" | cut -d'|' -f2)
    log "Heuristic (${LATEST##*/}): ${HEUR_FAIL:-?}/${HEUR_TOTAL:-?} fails"
fi

# 3) Rollback if heuristic fails > 5% (sign of code regression)
if [ -n "${HEUR_TOTAL:-}" ] && [ -n "${HEUR_FAIL:-}" ] && [ "$HEUR_TOTAL" -gt 50 ] 2>/dev/null; then
    FAIL_PCT=$((HEUR_FAIL * 100 / HEUR_TOTAL))
    if [ "$FAIL_PCT" -gt 5 ]; then
        log "REGRESSION DETECTED: ${FAIL_PCT}% heuristic fails — rolling back from autosave"
        cp "$AUTOSAVE/address_generator.py.good" "$REPO/MIID/miner/address_generator.py"
        cp "$AUTOSAVE/generate_variations.py.good" "$REPO/MIID/miner/generate_variations.py"
        cp "$AUTOSAVE/miner.py.good" "$REPO/neurons/miner.py"
        pm2 restart miid-miner >/dev/null 2>&1
        log "Rollback complete, miner restarted"
    fi
fi

# 4) Nominatim rate-limit status (info only)
NOM_CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
  -H "User-Agent: location search" \
  "https://nominatim.openstreetmap.org/search?q=Paris&format=json&limit=1" 2>/dev/null)
log "Nominatim: HTTP $NOM_CODE"

# 5) Crashes in the error log since last tick (rough count)
CRASH_COUNT=$(tail -n 1000 /root/.pm2/logs/miid-miner-error.log 2>/dev/null | grep -cE "Traceback|Exception|Error:" || true)
log "Recent crash markers in last 1000 err-log lines: $CRASH_COUNT"

# 6) Phon Below sanity — Pass 1 of our replacement logic should always consume these
BAD_BELOW=$(tail -n 5000 /root/.pm2/logs/miid-miner-out.log 2>/dev/null | \
  grep -c "phon_counts.*'Below': [1-9]" || true)
log "Distribution ticks with phon-Below present (pre-replacement): $BAD_BELOW"

# 7) Pull any PRs that were merged into the fork's auto-improve branch
#    (remote agent opens PRs there; user merges; this syncs them down)
cd "$REPO" 2>/dev/null
if git remote | grep -q "^fork$"; then
    if git fetch fork auto-improve --quiet 2>/dev/null; then
        LOCAL_HEAD=$(git rev-parse HEAD 2>/dev/null)
        REMOTE_HEAD=$(git rev-parse fork/auto-improve 2>/dev/null)
        if [ -n "$REMOTE_HEAD" ] && [ "$LOCAL_HEAD" != "$REMOTE_HEAD" ]; then
            # Only merge if working tree is clean on tracked files; skip otherwise
            if git diff --quiet --exit-code -- MIID/miner/address_generator.py MIID/miner/generate_variations.py neurons/miner.py 2>/dev/null; then
                log "Syncing fork/auto-improve → local"
                git merge --ff-only fork/auto-improve 2>&1 | tail -3 >> "$LOG"
                # Refresh autosave to reflect new good state
                cp MIID/miner/address_generator.py "$AUTOSAVE/address_generator.py.good" 2>/dev/null
                cp MIID/miner/generate_variations.py "$AUTOSAVE/generate_variations.py.good" 2>/dev/null
                cp neurons/miner.py "$AUTOSAVE/miner.py.good" 2>/dev/null
                pm2 restart miid-miner >/dev/null 2>&1
                log "Merged new changes and restarted miner"
            else
                log "Local changes present; skipping fork merge"
            fi
        fi
    fi
fi

log "=== tick done ==="
