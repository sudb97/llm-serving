# M0.5 blocker

Date: 2026-11-22. The stack is stopped. `kind get clusters` is empty. Cgroup v2 was not enabled. WSL was not unregistered. Docker Desktop’s disk was not moved.

`slurm.conf` for this run:

```
ProctrackType=proctrack/linux
TaskPlugin=task/none
```

`task/none` was not rejected. `slurmd` exited before it loaded the task plugin. There is no `proctrack_linux.so` in the Ubuntu 24.04 Slurm 23.11.4 package (the linux tracker file is `proctrack_linuxproc.so`). That name was not the error this run hit.

`sinfo` did not show idle workers:

```
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
debug*       up   infinite      2   unk* worker[1-2]
```

`sbatch` was not run. No completed job log.

Exact worker error:

```
slurmd-worker1: error: can't stat /sys/fs/cgroup/systemd/: No such file or directory
slurmd-worker1: error: Unable to initialize cgroup plugin
slurmd-worker1: error: slurmd initialization failed
```

`slurmd-worker2` printed the same three lines. Slurm 23.11 still initializes the cgroup plugin during `slurmd` startup. With the cgroup filesystem hidden so cgroup v2 would not be turned on, startup stops on that stat. No hello job can be submitted until `slurmd` stays up.

Earlier, with cgroup v2 left to initialize, job 1 was submitted and held (`launch failed requeued held`, `Holding JobId=1 due to prolog failure`). Those lines are the old `sbatch.txt` and `squeue.txt` in this folder. They are not a completed log.
