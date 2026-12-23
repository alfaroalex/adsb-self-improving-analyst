#!/usr/bin/env bash
# Start llama-server on one GPU of the XR5610 (Ubuntu, 2x NVIDIA L4), restarting it if it exits.
#   ./serve_l4.sh 0 8080      GPU 0 on port 8080
#   ./serve_l4.sh 1 8081      GPU 1 on port 8081
#   MODEL=Qwen3.8-27B-Q4_K_M.gguf CTX=8192 PAR=1 BUDGET=0 ./serve_l4.sh 0 8080   the judge
#     (Qwen is 19.4 GB of the L4's 22.5 GB: one slot, 8k context, thinking off)
# Run each inside tmux so it survives the SSH session:  tmux new -d -s l4-0 './serve_l4.sh 0 8080'
#
# Same model and flags as scripts/serve.ps1 on the Windows PC, plus:
#   CUDA_VISIBLE_DEVICES=N   this server sees only GPU N, so the two servers never share a card
#   --host 0.0.0.0           listen on the network, not just this machine
#   --api-key-file           requests without this key are refused (the file is mode 600, so the key
#                            never shows in `ps`); the Windows side reads the same key from config.local.yaml
#   --parallel 2, -c 32768   two concurrent requests, 16k tokens of context each (same per-request
#                            context as the PC)
# llama.cpp is the official b13591 Linux CUDA 12.8 build, unpacked in ~/llama.cpp with its CUDA
# runtime libraries, so no CUDA toolkit install (or sudo) was needed.
set -u
GPU=${1:?gpu index}
PORT=${2:?port}
DIR=$HOME/llama.cpp
MODEL=${MODEL:-gpt-oss-20b-MXFP4.gguf}
CTX=${CTX:-32768}            # total context, shared by the PAR slots
PAR=${PAR:-2}
BUDGET=${BUDGET:--1}         # reasoning budget: -1 unlimited, 0 no thinking
export LD_LIBRARY_PATH=$DIR/llama-b13591:$DIR/cudart-llama-b13591-bin-ubuntu-cuda-12.8-x64
export CUDA_VISIBLE_DEVICES=$GPU
while true; do
    "$DIR/llama-b13591/llama-server" -m "$HOME/models/$MODEL" -ngl 999 -c "$CTX" --parallel "$PAR" \
        --reasoning-budget "$BUDGET" -fa on --metrics --jinja --host 0.0.0.0 --port "$PORT" \
        --api-key-file "$DIR/api_key"
    echo "llama-server exited with code $? at $(date +%T); restarting in 3 s"
    sleep 3
done
