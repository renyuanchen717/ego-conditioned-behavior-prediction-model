#!/bin/bash
cd "$(dirname "$0")" || exit 1
set -e
for label in disabled_isolated all_isolated; do
    AUDIT=0 bash test.sh "$label" 168c4e592f1b5984-s2,948201ecfe2c560a-s2,003445cf99235331 12
done
