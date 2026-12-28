#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
set -e
REPLAY_FIRST=1 bash test.sh disabled_panel 168c4e592f1b5984-s2,003445cf99235331 1 2
INTERVENTION=1 PROFILE_BATCH=1 bash test.sh final_intervention 003445cf99235331 3
bash test.sh panel 168c4e592f1b5984-s2,948201ecfe2c560a-s2,cd0e827efbe85a8f-s2,71f182558ee95100-s6,d453b49dafae5dd5,d13124fa683654b4,d8a23f0cb78e5938,d3be3fa904135dd9,c88e29a426805b27,d173d3a1c8fb5e8a 3 2
