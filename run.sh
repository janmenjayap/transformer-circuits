#!/bin/bash
# Wrapper: sets LD_LIBRARY_PATH so the conda env's libstdc++ is loaded
# (otherwise scipy's _highspy native lib fails to find CXXABI_1.3.15 on
# the host glibc). Usage:  ./run.sh scripts/exp01_bigram.py
set -e
ENV_LIB=/home/colligo/miniconda3/envs/transformer-circuits/lib
export LD_LIBRARY_PATH="$ENV_LIB:${LD_LIBRARY_PATH:-}"
exec conda run -n transformer-circuits --no-capture-output python "$@"
