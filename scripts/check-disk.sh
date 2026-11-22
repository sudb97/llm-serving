#!/usr/bin/env bash
# Print disk, Docker, and memory. Exit non-zero if C: is under 10 GB free
# or D: is under 20 GB free. Never ignore a full C:.
set -u

echo "=== df -h /mnt/d /mnt/c ==="
df -h /mnt/d /mnt/c

echo "=== docker system df ==="
if command -v docker >/dev/null 2>&1; then
  docker system df || echo "docker system df failed (engine not reachable)"
else
  echo "docker: not installed"
fi

echo "=== free -h ==="
free -h

c_free_kb="$(df -Pk /mnt/c | awk 'NR==2 {print $4}')"
d_free_kb="$(df -Pk /mnt/d | awk 'NR==2 {print $4}')"
c_free_gb="$(awk -v k="$c_free_kb" 'BEGIN {printf "%.2f", k/1024/1024}')"
d_free_gb="$(awk -v k="$d_free_kb" 'BEGIN {printf "%.2f", k/1024/1024}')"
echo "parsed_free_gb c=${c_free_gb} d=${d_free_gb}"

fail=0
if awk -v k="$c_free_kb" 'BEGIN {exit !(k+0 < 10*1024*1024)}'; then
  echo "FAIL: /mnt/c has under 10 GB free (${c_free_gb} GB)"
  fail=1
fi
if awk -v k="$d_free_kb" 'BEGIN {exit !(k+0 < 20*1024*1024)}'; then
  echo "FAIL: /mnt/d has under 20 GB free (${d_free_gb} GB)"
  fail=1
fi

if [ "$fail" -eq 0 ]; then
  echo "PASS"
fi
exit "$fail"
