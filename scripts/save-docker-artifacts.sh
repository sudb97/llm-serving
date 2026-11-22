#!/usr/bin/env bash
# Repeat the M0.3 image-id and compose-log capture.
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
day="${1:-$(date +%F)}"
src="artifacts/docker/${day}"
dst="results/docker/${day}"
mkdir -p "$src" "$dst"
docker images --digests > "${src}/images.txt"
docker compose -f docker/compose.yaml logs > "${src}/compose.log" || echo "compose logs failed" >> "${src}/compose.log"
cp -a "${src}/." "${dst}/"
echo "saved ${src} and ${dst}"
