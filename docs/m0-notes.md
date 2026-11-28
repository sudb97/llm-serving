# M0 notes

Laptop practice only. No GPU, no model, $0. The [timeline](progress.html) is the status. This page is the meaning.

## What is on the laptop

- **WSL.** Linux inside Windows. Docker, kind, and Slurm ran here. Open it with `wsl -d Ubuntu`.
- **10 GB cap.** Set in `.wslconfig` so WSL cannot use all 24 GB and freeze Windows. A laptop limit, not a model limit.
- **Harness.** Your test program. It sends the same questions to a server and writes the times. It is a stopwatch, not the chat product.
- **Fake server.** A small Docker program that speaks the same door as ChatGPT: `POST /v1/chat/completions`, reply in pieces. Fixed text, fixed delay, no model. The pieces are how time-to-first-token and time-per-token get measured.
- **kind.** A one-node Kubernetes cluster inside Docker, for practicing the files. Deleted after the fake server answered. Not the real cluster.
- **Slurm.** A job queue. `sbatch` ran a hello job on two local containers. Not two real machines.

## Where the real server will be

vLLM and TensorRT-LLM run on the RunPod GPU machine, with the model. The laptop harness only calls that machine’s address. Stop the pod and the server is gone.

A chatbot would be a separate small app: a text box, the pod address, and the earlier messages sent again each turn. The server does not remember the user. This project measures the server. It does not build that chat window yet.

## What M0 is for

M1 writes the real harness and the runbooks against this fake server. The same client later points at vLLM on the GPU.

M1 notes: [m1-notes.md](m1-notes.md).

## Still open

Docker Desktop on Windows does not stay up. Ubuntu’s Docker does, and that is the one that built the images. Updating Desktop needs an admin prompt.
