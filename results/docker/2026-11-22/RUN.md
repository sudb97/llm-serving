# M0.3 run

2026-11-22. Base image `python:3.12-slim` only.

```
source env/wsl-d-drive.sh
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml up --abort-on-container-exit
bash scripts/save-docker-artifacts.sh
```

`health.txt` is `curl` to `/health` from the harness container. `stream-chat.json` is one streaming chat per prompt. Images in `images.txt` are the two local tags built from that slim base.
