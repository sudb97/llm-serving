#!/bin/bash
# CLOUD ONLY. Do not install or run Nsight on the laptop.
set -euo pipefail
echo "nsys-short.sh is cloud only. Nsight is not installed here."
echo "On the rented GPU machine, one or two minutes is enough:"
echo "  nsys profile -o results/trace/<date>/short --stats=true -- <short harness run>"
exit 0
