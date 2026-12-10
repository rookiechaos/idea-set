# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

# 1. Install Python 3.11 + C++/CUDA JIT toolchain (for TorchInductor / Triton) + sandbox CLI tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
        build-essential \
        ninja-build \
        pkg-config \
        libomp-dev \
        git \
        ripgrep \
        jq \
        patch \
        diffutils \
        findutils \
        coreutils \
        procps \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 2. Create isolated venv
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:/usr/local/cuda/bin:${PATH}" \
    CUDA_HOME="/usr/local/cuda" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# 3. Lock PyTorch CUDA 12.4 / Triton 3.1.0 and scientific deps
RUN pip install --no-cache-dir --upgrade \
        pip==24.3.1 \
        setuptools==75.6.0 \
        wheel==0.45.1 \
    && pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1+cu124 \
        triton==3.1.0 \
    && pip install --no-cache-dir \
        numpy==1.26.4 \
        scipy==1.14.1 \
        pytest==8.3.4 \
        pytest-timeout==2.3.1 \
        einops==0.8.0 \
        packaging==24.2

# 4. Build-time static check
RUN python -c "\
import sysconfig, pathlib, torch, triton, pytest, numpy; \
assert torch.version.cuda == '12.4', f'Unexpected CUDA: {torch.version.cuda}'; \
assert triton.__version__ == '3.1.0', f'Unexpected Triton: {triton.__version__}'; \
py_h = pathlib.Path(sysconfig.get_path('include')) / 'Python.h'; \
assert py_h.is_file(), f'Missing Python.h at {py_h}'; \
print('Build-time dependency check OK:', torch.__version__, 'triton', triton.__version__)"

# 5. Pre-create JIT caches and enforce offline lock
RUN mkdir -p /workspace /tmp/triton_cache /tmp/inductor_cache /opt/torch_cache \
    && chmod 1777 /tmp/triton_cache /tmp/inductor_cache

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_INDEX=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TORCH_HOME="/opt/torch_cache" \
    TRITON_CACHE_DIR="/tmp/triton_cache" \
    TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cache"

WORKDIR /workspace
CMD ["tail", "-f", "/dev/null"]
