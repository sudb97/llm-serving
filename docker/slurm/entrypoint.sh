#!/bin/bash
set -eu

mkdir -p /run/munge /var/log/munge /var/lib/munge /etc/munge \
  /var/log/slurm /var/spool/slurmctld /var/spool/slurmd /mnt/shared
chown slurm:slurm /var/log/slurm /var/spool/slurmctld /var/spool/slurmd

if [ "${ROLE:-}" = "controller" ]; then
  if [ ! -s /mnt/shared/munge.key ]; then
    dd if=/dev/urandom bs=1 count=1024 of=/mnt/shared/munge.key status=none
    chmod 644 /mnt/shared/munge.key
  fi
else
  for _ in $(seq 1 40); do
    if [ -s /mnt/shared/munge.key ]; then
      break
    fi
    sleep 1
  done
  if [ ! -s /mnt/shared/munge.key ]; then
    echo "munge key never appeared" >&2
    exit 1
  fi
fi

cp /mnt/shared/munge.key /etc/munge/munge.key
chown root:root /var/log/munge /var/lib/munge /etc/munge /etc/munge/munge.key /run/munge
chmod 755 /var/log/munge /var/lib/munge /etc/munge /run/munge
chmod 400 /etc/munge/munge.key
munged

case "${ROLE:-}" in
  controller)
    exec slurmctld -D -vvv
    ;;
  worker)
    # slurmd looks for a systemd scope under system.slice, and on this
    # host cgroup namespace that path is already inside system.slice.
    mkdir -p /sys/fs/cgroup/system.slice/system.slice
    exec slurmd -D -N "${NODE_NAME:?NODE_NAME is required}"
    ;;
  *)
    exec "$@"
    ;;
esac
