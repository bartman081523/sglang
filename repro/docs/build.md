# Build

Tested environment: Ubuntu 24.04, Python 3.12.3, pip 26.3, NVIDIA driver 595, CUDA 13.0 wheels (torch 2.14.1+cu130),
8 GPUs per node (8x H200, 8x B200 or 8x B300). TP 8 for every model; EP 8 for DeepSeek-V4.1-Flash.

1. Check out the branch for your model: `git checkout release/v41` or `git checkout release/glm53`.
2. Make a fresh venv with Python 3.12.3 and pip 26.3.
3. Install the pinned packages as binary wheels from PyPI, without dependency resolution:
   `pip install --no-deps --only-binary=:all: -r repro/pins/v41-pins.txt` (DeepSeek-V4.1) or
   `repro/pins/glm53-pins.txt` (GLM-5.3). The two lists differ only in a few unrelated minor versions.
4. Install SGLang from this tree, editable and without dependencies:
   `PIP_CONSTRAINT=repro/pins/build-constraints.txt SGLANG_BUILD_RUST_EXTS=none SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0 pip install --no-deps -e python`
   (the constraints pin only the PEP 517 build environment).
5. CUDA 13 wheel layout fixes, inside `<venv>/lib/python3.12/site-packages/nvidia/cu13`:
   - `lib64 -> lib` (symlink), and `lib/libcudart.so -> libcudart.so.13`;
   - DeepSeek-V4.1 only: `lib/libnvrtc.so -> ../lib/libnvrtc.so.13`.
6. Add `#define CCCL_DISABLE_CTK_COMPATIBILITY_CHECK` directly before the `#ifndef CCCL_DISABLE_CTK_COMPATIBILITY_CHECK`
   line in both copies of `cuda_toolkit.h`: `nvidia/cu13/include/cccl/cuda/std/__cccl/` and
   `flashinfer/data/cccl/libcudacxx/include/cuda/std/__cccl/` (under site-packages).
7. Environment for every launch: `CUDA_HOME=<venv>/lib/python3.12/site-packages/nvidia/cu13`,
   `LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:$LD_LIBRARY_PATH`, `CCCL_DISABLE_CTK_COMPATIBILITY_CHECK=1`.
   On nodes without InfiniBand, `NCCL_NET=Socket`.
8. Optional on B200/B300: pre-fetch the FlashInfer cubins into a fresh cache dir before the first start
   (`FLASHINFER_WORKSPACE_BASE=<dir> python -m flashinfer download-cubin`) and launch with `SGLANG_CACHE_DIR=<dir>`.

CPU check of the tree (no GPU needed): with torch installed, `PYTHONPATH=python python -m pytest -q tests/capture`.

## Check the install

- `python -c "import sglang; print(sglang.__file__)"` must print a path inside this tree (`python/sglang/__init__.py`);
  anything else means a second SGLang is installed in the venv.
- The first server start on a fresh node compiles and autotunes kernels and fills the caches (FlashInfer, DeepGEMM,
  SGLang JIT); expect it to take much longer than later starts. Keep the cache directories between starts.

Next: `launch.md`, or the end-to-end walkthrough in `getting-started.md`.
