#!/bin/bash
set -eu
export VE_CENTER_IDM=all VE_SPEED_FRACTIONS=0.4,1.0 VE_IDM_LEADER_INTERVAL=8
bash "$(dirname "$0")/array_planning.sh" "$1"
