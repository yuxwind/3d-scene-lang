#!/bin/bash
# (Written by Claude.) Run a script in the ESAM env (torch 2.7 cu128, MinkowskiEngine 0.5.4 / mmcv 2.1 built for sm_90 PTX -> Blackwell JIT).
#   CUDA_VISIBLE_DEVICES=g ./run.sh esam_s3.py <scene> ...
export LD_LIBRARY_PATH=/scr/xinyu/envs/esam_src/blas/lib:${LD_LIBRARY_PATH}
cd "$(dirname "$0")" && exec /scr/xinyu/envs/esam/bin/python "$@"
