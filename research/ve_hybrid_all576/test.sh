cd "$(dirname "$0")" || exit 1
source env.sh
set -eu
export RUN="$1" TOKENS="$2" PREFIX_STEPS="$3" WORKERS="${4:-1}" AUDIT="${AUDIT:-1}"
if [[ $RUN == disabled* ]]; then export RESEARCH_CONFIG="$AROOT/configs/disabled.json"; fi
python launch.py >"$VE_WORK/$RUN.log" 2>&1
