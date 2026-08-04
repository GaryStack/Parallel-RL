#!/usr/bin/env bash
# Named entry point for the LoRA single-task runs used in the analysis.
set -euo pipefail
script_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
exec bash "$script_root/scripts/train_task.sh" "$@"
