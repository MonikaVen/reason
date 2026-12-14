#!/usr/bin/env bash
# Start the experiment desk, then serve each selected local model with vLLM.
# One model is loaded at a time on 127.0.0.1:8000. There is no API key and no
# remote host. Press Enter to unload the current model and start the next.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HOST="127.0.0.1"
PORT="8000"
DESK_PORT="3847"
LIST="$ROOT/models.txt"
LOG="/tmp/reason-vllm.log"

vllm_pid=""
desk_pid=""

trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf "%s" "$value"
}

stop_vllm() {
  if [[ -z "$vllm_pid" ]]; then
    return
  fi
  kill -- "-$vllm_pid" 2>/dev/null || kill "$vllm_pid" 2>/dev/null || true
  wait "$vllm_pid" 2>/dev/null || true
  vllm_pid=""
}

cleanup() {
  stop_vllm
  if [[ -n "$desk_pid" ]]; then
    kill "$desk_pid" 2>/dev/null || true
    wait "$desk_pid" 2>/dev/null || true
    desk_pid=""
  fi
}

trap cleanup EXIT
trap 'exit 130' INT TERM

models=()
if [[ $# -gt 0 ]]; then
  models=("$@")
elif [[ -f "$LIST" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    line="$(trim "$line")"
    [[ -z "$line" ]] && continue
    models+=("$line")
  done <"$LIST"
fi

if [[ ${#models[@]} -eq 0 ]]; then
  echo "No models selected. Add one model id per line in models.txt, or pass ids to npm run startup." >&2
  exit 1
fi

if [[ ! -t 0 ]]; then
  echo "Run npm run startup in a terminal. Each model stays loaded until you press Enter." >&2
  exit 1
fi

if ! command -v vllm >/dev/null 2>&1; then
  if ! command -v python3 >/dev/null 2>&1 || ! python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"; then
    echo "vLLM is not installed. On this machine: pip install vllm" >&2
    exit 1
  fi
fi

if ! curl -sf --max-time 2 "http://${HOST}:${DESK_PORT}/api/catalog" >/dev/null; then
  echo "Starting the experiment desk on http://${HOST}:${DESK_PORT}"
  npm run dev >"/tmp/reason-desk.log" 2>&1 &
  desk_pid=$!
  ready=0
  for _ in $(seq 1 40); do
    if curl -sf --max-time 1 "http://${HOST}:${DESK_PORT}/api/catalog" >/dev/null; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "The desk did not answer. See /tmp/reason-desk.log" >&2
    exit 1
  fi
fi

echo "Serving ${#models[@]} model(s), one at a time, on http://${HOST}:${PORT}/v1"
echo "Desk: http://${HOST}:${DESK_PORT}"

index=0
for model in "${models[@]}"; do
  index=$((index + 1))
  echo
  echo "[${index}/${#models[@]}] Loading ${model}"
  if command -v vllm >/dev/null 2>&1; then
    setsid vllm serve "$model" --host "$HOST" --port "$PORT" --served-model-name "$model" >"$LOG" 2>&1 &
  else
    setsid python3 -m vllm.entrypoints.openai.api_server \
      --model "$model" \
      --host "$HOST" \
      --port "$PORT" \
      --served-model-name "$model" >"$LOG" 2>&1 &
  fi
  vllm_pid=$!

  ready=0
  for _ in $(seq 1 450); do
    if ! kill -0 "$vllm_pid" 2>/dev/null; then
      echo "vLLM stopped while loading ${model}. See ${LOG}" >&2
      exit 1
    fi
    if curl -sf --max-time 2 "http://${HOST}:${PORT}/v1/models" >/dev/null; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "vLLM did not become ready for ${model}. See ${LOG}" >&2
    exit 1
  fi

  echo "Ready. In the desk, choose Local vLLM and run a comparison."
  if [[ "$index" -lt ${#models[@]} ]]; then
    read -r -p "Press Enter to unload ${model} and load the next model. "
  else
    read -r -p "Press Enter to unload ${model} and stop. "
  fi
  echo "Stopping ${model}"
  stop_vllm
  for _ in $(seq 1 30); do
    if ! curl -sf --max-time 1 "http://${HOST}:${PORT}/v1/models" >/dev/null; then
      break
    fi
    sleep 0.5
  done
done

echo "Finished ${#models[@]} model(s)."
