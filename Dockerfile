# rigtune on the official vLLM image, which brings CUDA, PyTorch and vLLM.
# vLLM 0.33 needs a recent NVIDIA driver (595+); 0.29 needs 580+; on older drivers build with
#   --build-arg BASE_IMAGE=vllm/vllm-openai:v0.11.0
# CI builds this file on python:3.12-slim to check its own steps without pulling the vLLM image.
#
#   docker build -t rigtune .
#   docker run --gpus all --ipc=host -p 8000:8000 \
#     -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.rigtune:/root/.rigtune \
#     rigtune serve Qwen/Qwen2.5-3B-Instruct
#
# The two volumes keep downloaded models and calibrated profiles across restarts, so calibration runs
# once per machine. llama.cpp is not included; mount a llama-server binary and set LLAMA_SERVER to use it.
ARG BASE_IMAGE=vllm/vllm-openai:v0.33.0
FROM ${BASE_IMAGE}

WORKDIR /opt/rigtune
COPY pyproject.toml README.md LICENSE ./
COPY rigtune ./rigtune
RUN pip install --no-cache-dir ".[nvml]"

EXPOSE 8000
# Inside a container, only a server listening on every interface can be reached through -p; outside one,
# rigtune listens on this machine alone. Publish with -p 127.0.0.1:8000:8000 to keep the container local too.
ENV RIGTUNE_HOST=0.0.0.0
ENTRYPOINT ["rigtune"]
CMD ["--help"]
