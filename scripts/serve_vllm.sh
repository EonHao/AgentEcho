#!/usr/bin/env bash
# Serve an open model for the text protocols with an OpenAI-compatible vLLM server.
#   scripts/serve_vllm.sh SERVED_NAME WEIGHTS PORT [MAX_MODEL_LEN]
#   scripts/serve_vllm.sh mistralai/Ministral-3-3B-Instruct-2512 mistralai/Ministral-3-3B-Instruct-2512-BF16 8001 131072
#   scripts/serve_vllm.sh google/gemma-4-E4B-it google/gemma-4-E4B-it 8002
# Message contents are passed to the chat template as strings, as the in-process path (echo.latent) does: with
# the list format vLLM detects for multimodal templates, Gemma 4 appends a space to the system turn.
# MAX_MODEL_LEN defaults to 32768. Ministral 3 needs 131072 for the 17-agent scaling runs (a few transcripts pass
# 65536 tokens); Gemma 4's stay under 16k.
set -euo pipefail
NAME=$1; WEIGHTS=$2; PORT=$3; MAXLEN=${4:-32768}
exec vllm serve "$WEIGHTS" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization 0.90 --seed 0 --chat-template-content-format string
