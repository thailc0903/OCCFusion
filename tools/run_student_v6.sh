#!/usr/bin/env bash
set -euo pipefail
export STUDENT_VERSION=v6
exec bash "$(dirname "$0")/run_student_v2.sh" "$@"
