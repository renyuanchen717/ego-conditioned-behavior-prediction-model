#!/bin/bash
set -eu
export VE_PARALLEL_RELATION=1
bash "$(dirname "$0")/native_planning.sh" "$1"
