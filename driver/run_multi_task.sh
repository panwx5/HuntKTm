#!/bin/sh
set -eu

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Metax path: rely on RuntimeScheduler + workloader only.
./run_experiments_ae.sh figure-3
