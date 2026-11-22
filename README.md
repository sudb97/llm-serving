# llm-serving

Personal project: serve large language models the way a small data-centre setup would, and keep every measured number in `results/`.

Two paid phases come later, and only after an explicit yes:

- **Phase A.** One machine with two GPUs. Tensor-parallel vLLM and TensorRT-LLM, plus intra-node NCCL.
- **Phase B.** Two full Linux VMs. k3s, Slurm, and multi-node NCCL over Ethernet.

No invented numbers. A CV line waits until the matching file under `results/` exists.

Do not pull vLLM, TensorRT-LLM, CUDA, or Triton images on this laptop. Local work uses the CPU stand-in on `python:3.12-slim`.
