#!/usr/bin/env bash
# Start a local OpenAI-compatible vLLM server for the experiment desk.
# Binds to loopback only. The desk reads VLLM_BASE_URL, VLLM_MODEL, and VLLM_API_KEY.
set -euo pipefail

MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"

case "$HOST" in
  127.0.0.1 | localhost | ::1) ;;
  *)
    echo "vLLM stays on this machine. Set VLLM_HOST to 127.0.0.1, localhost, or ::1." >&2
    exit 1
    ;;
esac

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "VLLM_PORT must be a TCP port." >&2
  exit 1
fi

key_args=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  key_args+=(--api-key "$VLLM_API_KEY")
fi

base_url="http://${HOST}:${PORT}/v1"
if [[ "$HOST" == "::1" ]]; then
  base_url="http://[::1]:${PORT}/v1"
fi

echo "Serving ${MODEL} at ${base_url}"
echo "In another terminal:"
echo "  VLLM_BASE_URL=${base_url} VLLM_MODEL=${MODEL} npm run dev"
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  echo "Export the same VLLM_API_KEY for the desk. The value is not printed here."
fi

if command -v vllm >/dev/null 2>&1; then
  exec vllm serve "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name "$MODEL" \
    "${key_args[@]}" \
    "$@"
fi

if command -v python3 >/dev/null 2>&1 && python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"; then
  exec python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name "$MODEL" \
    "${key_args[@]}" \
    "$@"
fi

echo "vLLM is not installed. On the GPU machine: pip install vllm" >&2
exit 1
