#!/usr/bin/env bash
# Run every grokking grid on one GPU, in order. Resumable: finished runs are skipped.
set -e
cd "$(dirname "$0")/.."
for g in table1 slingshot benchmarks; do
  uv run python -m experiments.sweep "$g" --workers "${WORKERS:-12}"
done
