# M0 disk check after the Docker data move

Date: 23 November 2026. Sudarshan approved moving Docker Desktop’s data disk off `C:`.

## Move

`wsl --manage docker-desktop-data --move D:\DockerData` completed. Ubuntu was not unregistered. Its `BasePath` is still `D:\WSL\Ubuntu`.

A tar backup was written first: `D:\DockerData\docker-desktop-data-backup.tar` (3.26 GB). The move relocated the existing disk. It did not delete the images inside it.

| | Before | After |
| --- | --- | --- |
| C: free | 7.73 GB | 11.32 GB |
| D: free | 134.24 GB | 127.22 GB |

New VHDX: `D:\DockerData\ext4.vhdx` (3.72 GB).  
`docker-desktop-data` BasePath: `D:\DockerData`.  
Old path `C:\Users\sudb9\AppData\Local\Docker\wsl\data\ext4.vhdx`: gone.

The small `docker-desktop` engine distro is still at `C:\Users\sudb9\AppData\Local\Docker\wsl\distro` (about 0.13 GB). That was not the data disk.

## docker info

Docker Desktop 2.4 was started. The first start failed on an expired Kubernetes certificate. Those certificates were set aside at `D:\DockerData\pki-expired-backup` and regenerated. The engine still does not stay up: `mountpoint for devices not found` while creating its internal containers. The Windows `docker info` client cannot connect, so it does not print a root directory.

The engine that does answer is Docker 29.10.0 inside Ubuntu:

```
Docker Root Dir: /var/lib/docker
Server Version: 29.10.0
Operating System: Ubuntu 24.04 LTS
Total Memory: 9.713GiB
```

That directory is on the Ubuntu ext4 disk, `D:\WSL\Ubuntu\ext4.vhdx`, which is on `D:`. No GPU image was pulled.

## check-disk.sh

Run from `/mnt/d/Projects/llm-serving` on 23 November 2026. Exit: pass.

```
parsed_free_gb c=11.31 d=127.22
PASS
```

```
Filesystem      Size  Used Avail Use% Mounted on
D:\             932G  805G  128G  87% /mnt/d
C:\             238G  226G   12G  96% /mnt/c
```

`free -h` still shows about 10 GB:

```
Mem:  9.7Gi
Swap: 4.0Gi
```
