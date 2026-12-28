#!/bin/bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../ve_hybrid_all576"
source env.sh
set -u
unset AUDIT PREFIX_STEPS A2_VERIFY_COMPACT REPLAY_FIRST INTERVENTION PROFILE_BATCH
case "$1" in
  a2) src=a2_compact_test14_v1; cfg=a2.json;;
  a6) src=joint_compact_a6_full1; cfg=joint.json;;
  *) exit 2;;
esac
export RUN="route7_${1}_v1" WORKERS="${2:-5}"
export TOKENS=1075ba60960c564e,16a890626fa9570d,63aa10eaed9f53c5,69e91c91e4e65848,88ac8fc4c8b25a22,a36c1b943871552a,c24af34deb6f54bf
stage="$VE_WORK/$RUN/code"
if [[ ! -f "$stage/SHA256SUMS" ]]; then
  mkdir -p "$stage"
  (cd "$VE_WORK/$src/code" && sha256sum -c SHA256SUMS && cp *.py *.pt "$cfg" "$stage/")
  mv "$stage/optimized_forecast.py" "$stage/compact_base.py"
  cp "$here/route_overlay.py" "$stage/optimized_forecast.py"
  cp local_router.py "$stage/"
  cp launch.py "$stage/launch.py"
  sed -i "s/^signature=None/import hashlib\nsignature=hashlib.sha256((root\/'SHA256SUMS').read_bytes()).hexdigest()/;s/^def run(job):/assert len(jobs)==7 and all(b=='test14hard_reactive' for b,_ in jobs)\ndef run(job):/" "$stage/launch.py"
  (cd "$stage" && sha256sum *.py *.pt "$cfg" > SHA256SUMS)
fi
(cd "$stage" && sha256sum -c SHA256SUMS)
export JOINT_WEIGHTS="$VE_WORK/../WOMD_interaction/gate_study/joint_v1" A2_WEIGHTS="$stage"
export PYTHONPATH="$stage:$here:$here/..:$VE_WORK/../WOMD_interaction/candidate_study:$PYTHONPATH"
export RESEARCH_CONFIG="$stage/$cfg"
python "$stage/launch.py" >>"$VE_WORK/$RUN.log" 2>&1
