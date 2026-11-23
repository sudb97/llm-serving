# M0.1 disk check

Date: 2026-11-22 (capture `2026-11-22T11:48:11+00:00`). Machine: Windows 11, WSL 2.7.14.0.

## What was not moved

Ubuntu was not installed, so there was no Ubuntu `BasePath` on `C:` to unregister. `wsl --unregister` was not run.

These two Docker Desktop distros are still on `C:` and were left registered:

- `docker-desktop-data` → `\\?\C:\Users\sudb9\AppData\Local\Docker\wsl\data`
- `docker-desktop` → `\\?\C:\Users\sudb9\AppData\Local\Docker\wsl\distro`

Docker Desktop’s disk image was not relocated. It is still `C:\Users\sudb9\AppData\Local\Docker\wsl\data\ext4.vhdx` (about 3.72 GB when checked before this work; last write 13 Sep 2026). `D:\DockerData` exists and was not set as Docker Desktop’s disk location. Desktop settings still have `dataFolder` = `C:\ProgramData\DockerDesktop\vm-data` and `diskPath` = null. Docker Desktop 2.4.0 (client 19.03.13) was not started, so image pulls would not grow that `C:` file.

The engine used for M0 is Docker Engine 29.10.0 inside the new Ubuntu distro. `Docker Root Dir` is `/var/lib/docker`. That directory is inside `D:\WSL\Ubuntu\ext4.vhdx` (2.2 GB at this capture). Overlay storage needs a Linux filesystem, so the image store stays in that ext4 file on `D:` rather than on the Windows mount `/mnt/d`.

## Cap

`C:\Users\sudb9\.wslconfig`:

```ini
[wsl2]
memory=10GB
processors=4
swap=4GB
swapFile=D:\\WSL\\swap.vhdx
localhostForwarding=true
```

`free -h` (about 10 GB, not 24 GB) and `nproc` (4):

```
               total        used        free      shared  buff/cache   available
Mem:           9.7Gi       537Mi       8.7Gi       3.5Mi       646Mi       9.2Gi
Swap:          4.0Gi          0B       4.0Gi
```

```
4
```

Swap file: `D:\WSL\swap.vhdx` (thin file, 36 MB on disk; `free` reports 4.0 GiB).

## Lxss BasePath

```
DistributionName : docker-desktop-data
BasePath         : \\?\C:\Users\sudb9\AppData\Local\Docker\wsl\data

DistributionName : Ubuntu
BasePath         : D:\WSL\Ubuntu

DistributionName : docker-desktop
BasePath         : \\?\C:\Users\sudb9\AppData\Local\Docker\wsl\distro
```

Ubuntu was created with `wsl --import Ubuntu D:\WSL\Ubuntu D:\caches\ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz --version 2`. The VHDX was born on `D:`.

## docker info root

```
Server Version: 29.10.0
Storage Driver: overlayfs
Operating System: Ubuntu 24.04 LTS
CPUs: 4
Total Memory: 9.713GiB
Docker Root Dir: /var/lib/docker
```

`command -v docker` → `/usr/bin/docker`. No images pulled yet at this capture.

## df and the disk script

`pwd` was `/mnt/d/Projects/llm-serving`. `touch` on that tree succeeded.

```
Filesystem      Size  Used Avail Use% Mounted on
D:\             932G  795G  138G  86% /mnt/d
C:\             238G  229G  8.6G  97% /mnt/c
```

`bash scripts/check-disk.sh` exit code **1**:

```
parsed_free_gb c=8.51 d=137.27
FAIL: /mnt/c has under 10 GB free (8.51 GB)
```

`D:` is above the 20 GB line. `C:` was already under 10 GB before this work (PowerShell free space 8.52 GB at the start, 8.52 GB just after the Ubuntu import). It did not drop by gigabytes. The script is doing what it should: it refuses to pass while `C:` is under 10 GB. Later M0 steps still ran, and new large files went to `D:`.

## Get-PSDrive at the start of M0

```
Name         Used         Free
C    245571276800   9148801024
D    850140655616 150045655040
```

About 8.52 GB free on `C:` and 139.74 GB free on `D:`.

## After the M0 dry runs

PowerShell free space at the end: `C:` 8.04 GB, `D:` 134.2 GB. `C:` fell by about half a gigabyte, not by several gigabytes. The new Ubuntu VHDX and the image store are on `D:`.

`docker images` inside Ubuntu, after kind was deleted and the Slurm stack was stopped:

- `llm-serving-standin:latest` and `llm-serving-harness:latest` (built from `python:3.12-slim`)
- `llm-serving-slurm:latest` (built from `ubuntu:24.04`)
- `kindest/node` (the kind node image)

No vLLM, TensorRT-LLM, CUDA, or Triton image. Docker Desktop’s `ext4.vhdx` was not moved.

## 23 Nov 2026

The data disk was moved. See `results/docker/2026-11-23/m0-disk-check.md`.
