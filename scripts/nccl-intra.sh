#!/bin/bash
# CLOUD ONLY. Run on the rented 2x GPU machine. Do not run on the laptop.
set -euo pipefail
echo "nccl-intra.sh is cloud only. It was not run on the laptop."
echo "Build nccl-tests on the pod if needed, then record allreduce and allgather bus GB/s."
echo "Example shape, confirm the binary path on the day:"
echo "  ./build/all_reduce_perf -b 8 -e 1G -f 2 -g 2"
echo "  ./build/all_gather_perf -b 8 -e 1G -f 2 -g 2"
exit 0
