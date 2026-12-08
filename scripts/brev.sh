#!/usr/bin/env bash
# Run the cheo bench on an NVIDIA Brev GPU instance from your laptop.
#   scripts/brev.sh up [GPU_NAME]                  create instance (default: A6000 48 GB, cheapest match)
#   scripts/brev.sh push CORPUS.jsonl [RUN.json]   upload and start a run in the background
#   scripts/brev.sh status                         run state and log tail
#   scripts/brev.sh pull [DIR] [--stop]            download results (default runs/<timestamp>)
#   scripts/brev.sh stop | delete                  stop (stoppable types only) | delete instance
# Needs: brew install brevdev/homebrew-brev/brev && brev login.
# The instance bills per hour while running. Stop it when a run is done.
# MAX_PRICE (default 1.20 $/hr) caps the offers `up` may pick.
# Optional: BASE_CACHE=runs/<ts>/out/base reuses earlier base results; set "base_cache": "base_cache" in RUN.json.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
NAME="${BREV_INSTANCE:-cheo-gpu}"
REMOTE="cheo-run"   # relative to the instance user's home

up() {
  # Only the 3 cheapest offers at or under MAX_PRICE $/hr: `brev create` would otherwise fall back
  # to every match, including 8-GPU instances.
  local gpu="${1:-A6000}" max="${MAX_PRICE:-1.20}" offers types
  offers="$(brev search gpu --gpu-name "$gpu" --min-disk 80 --sort price)"
  types="$(awk -v max="$max" 'NR > 1 && NF { p = $NF; sub(/^\$/, "", p); if (p + 0 > 0 && p + 0 <= max + 0) print $1 }' \
    <<<"$offers" | head -3 | paste -sd, -)"
  [[ -n "$types" ]] || { echo "no $gpu offer at <= \$$max/hr; try another GPU or MAX_PRICE" >&2; exit 1; }
  echo "$offers" | head -6
  echo "== create $NAME, trying in order: $types"
  brev create "$NAME" --type "$types" --timeout 900   # boot takes ~6-7 min
}

halt() {
  # Some offers (e.g. shadeform A6000) cannot be stopped; delete those instead.
  brev stop "$NAME" || {
    echo "this instance type cannot be stopped; it bills until you run: scripts/brev.sh delete" >&2
    return 1
  }
}

push() {
  local corpus="${1:?usage: push CORPUS.jsonl [RUN.json]}" run="${2:-$ROOT/examples/run.json}"
  local data="$BUILD/brev-data" name epochs
  name="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("corpus","corpus.jsonl"))' "$run")"
  epochs="$(python3 -c 'import json,sys;print(max(1,round(json.load(open(sys.argv[1])).get("train",{}).get("epochs",2))))' "$run")"

  echo "== local check"
  (cd "$ROOT" && python3 -m cheo check "$corpus" --epochs "$epochs" --max-findings 10) \
    || { echo "corpus has errors; fix them before paying for GPU time" >&2; exit 1; }

  rm -rf "$data"; mkdir -p "$data"
  rsync -a --exclude __pycache__ "$ROOT/cheo" "$data/"
  cp "$ROOT/kaggle/kernel.py" "$data/kernel.py"
  cp "$run" "$data/run.json"
  cp "$corpus" "$data/$name"
  if [[ -n "${BASE_CACHE:-}" ]]; then rsync -a "$BASE_CACHE/" "$data/base_cache/"; fi
  cat > "$data/run.sh" <<'EOF'
#!/usr/bin/env bash
# Runs on the instance. First run creates ~/cheo-venv (a few minutes); later runs reuse it.
set -uo pipefail
cd "$HOME/cheo-run"
echo running > status
VENV="$HOME/cheo-venv"
# Triton (used by unsloth) compiles CUDA helpers at runtime: needs a C compiler and Python headers.
if ! command -v gcc >/dev/null || ! python3 -c 'import sysconfig,os,sys;sys.exit(not os.path.exists(sysconfig.get_paths()["include"]+"/Python.h"))'; then
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential python3-dev \
    || { echo failed > status; exit 1; }
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV" || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv "$VENV"; } \
    || { echo failed > status; exit 1; }
  "$VENV/bin/pip" install -q -U pip || { echo failed > status; exit 1; }
fi
# tinyBenchmarks: needed by lm-eval's tiny* tasks for their metrics.
if ! "$VENV/bin/python" -c 'import unsloth, lm_eval, tinyBenchmarks' 2>/dev/null; then
  "$VENV/bin/pip" install -q "unsloth==2026.12.4" "lm-eval==0.4.13" "tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks" \
    || { echo failed > status; exit 1; }
fi
if "$VENV/bin/python" in/kernel.py --input in --out out --no-install; then echo done > status; else echo failed > status; fi
EOF

  echo "== upload to $NAME:$REMOTE"
  brev exec "$NAME" "rm -rf $REMOTE && mkdir -p $REMOTE"
  brev copy "$data" "$NAME:$REMOTE/in"
  brev exec "$NAME" "nohup bash $REMOTE/in/run.sh > $REMOTE/run.log 2>&1 < /dev/null &"
  echo "started. check: scripts/brev.sh status    results: scripts/brev.sh pull --stop"
  echo "the instance bills until you run: scripts/brev.sh stop (or delete)"
}

status() {
  brev exec "$NAME" "echo state: \$(cat $REMOTE/status 2>/dev/null || echo none); tail -n 20 $REMOTE/run.log 2>/dev/null; cat $REMOTE/out/timings.json 2>/dev/null"
}

pull() {
  local dir="" stop=0
  for arg in "$@"; do [[ "$arg" == "--stop" ]] && stop=1 || dir="$arg"; done
  dir="${dir:-$ROOT/runs/$(date +%Y%m%d-%H%M%S)}"
  mkdir -p "$dir"
  brev copy "$NAME:$REMOTE/out" "$dir/out"
  brev copy "$NAME:$REMOTE/run.log" "$dir/run.log" || true
  if [[ -f "$dir/out/report.json" ]]; then cat "$dir/out/report.json"; else
    echo "no report.json yet; see $dir/run.log and $dir/out/logs/"; fi
  if (( stop )); then halt; else echo "instance still running: scripts/brev.sh stop (or delete)"; fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  up) up "$@" ;;
  push) push "$@" ;;
  status) status ;;
  pull) pull "$@" ;;
  stop) halt ;;
  delete) brev delete "$NAME" ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
