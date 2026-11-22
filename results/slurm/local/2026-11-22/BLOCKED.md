# M0.5 blocker

Date: 2026-11-22. The stack was stopped after this attempt. `kind get clusters` was empty before the run and is empty again.

`sinfo` showed both workers idle:

```
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
debug*       up   infinite      2   idle worker[1-2]
```

`sbatch /jobs/job-hello.sh` printed `Submitted batch job 1`. The job did not finish. `squeue` stayed at:

```
JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)
1     debug     hello root PD 0:00 1 (launch failed requeued held)
```

No `slurm-*.out` file was written. The controller log says `Holding JobId=1 due to prolog failure`. The worker log says `slurmstepd failed to send return code` and `Controller cpu is not enabled`. On this WSL cgroup layout, enabling those controllers returns `Device or resource busy`, so the step never starts.

This is a local two-container dry run, not a multi-node cluster. Images used: `ubuntu:24.04` plus the Slurm packages. No GPU image.
