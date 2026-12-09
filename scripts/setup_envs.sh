#!/usr/bin/env bash
# One-time setup on the machine that runs the benchmark (Linux recommended; needs Java 8+ for ScienceWorld).
#   conda create -n agentbench python=3.11 -y && conda activate agentbench
#   bash scripts/setup_envs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -e ".[alfworld,sciworld,appworld,dev]" gdown

# ALFWorld + ScienceWorld game data and split files, same as MPO (used by ReflAct and VBL)
mkdir -p third_party && cd third_party
if [ ! -d data/alfworld ]; then
  gdown https://drive.google.com/uc?id=1hV7EQcWWaWNErTCBbGAltqBMwQGcTe0E   # data.tar.gz
  gdown https://drive.google.com/uc?id=1aDp4akN3PK-pMfe0kET6d-eVvcqK2ouy   # env_libs.tar.gz
  tar -xzf data.tar.gz && tar -xzf env_libs.tar.gz && rm -f data.tar.gz env_libs.tar.gz
fi
cd ..

# AppWorld engine + data
appworld install
appworld download data

cat <<MSG

Done. Add to your shell profile:
  export ALFWORLD_DATA=$PWD/third_party/data/alfworld
  export SCIWORLD_DATA=$PWD/third_party/data/sciworld
Optional (MPO's patched jar):  --set env_configs... or edit configs/envs/sciworld.yaml jar_path:
  $PWD/third_party/env_libs/scienceworld/scienceworld.jar
MSG
