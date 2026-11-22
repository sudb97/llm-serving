FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        munge \
        slurm-wlm \
        slurmctld \
        slurmd \
        slurm-client \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY slurm.conf /etc/slurm/slurm.conf
COPY cgroup.conf /etc/slurm/cgroup.conf
COPY entrypoint.sh /entrypoint.sh
RUN chmod 644 /etc/slurm/slurm.conf /etc/slurm/cgroup.conf \
    && chmod 755 /entrypoint.sh \
    && mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/munge \
    && chown slurm:slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm \
    && chown munge:munge /run/munge

ENTRYPOINT ["/entrypoint.sh"]
