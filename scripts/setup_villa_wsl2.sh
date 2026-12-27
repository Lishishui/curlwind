#!/usr/bin/env bash
set -euo pipefail

# Build official ScrollPrize/villa (pinned commit) inside Ubuntu/WSL2
# including C++ vc_object_store, vc_reader, vc_spiral, and Linux Triton.
#
# Optional environment variables:
#   VILLA_ROOT                  Install root on native Linux ext4 (default: /root/villa_p2)
#   VILLA_COMMIT                Pinned ScrollPrize/villa SHA (default: 54e1f07...)
#   CMAKE_BUILD_PARALLEL_LEVEL  Parallel C++ compiler jobs (default: nproc on Colab, 2 on WSL2/laptops)
#   UV_DEFAULT_INDEX            Optional PyPI mirror URL
#   UV_PYTORCH_INDEX            Optional PyTorch cu128 wheel index URL
#   UV_PYTHON_INSTALL_MIRROR    Optional python-build-standalone mirror URL
VILLA_ROOT="${VILLA_ROOT:-/root/villa_p2}"
VILLA_COMMIT="${VILLA_COMMIT:-54e1f07ad8097953035351f4b1db834ee1d59c99}"
if [ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
  BUILD_JOBS="${CMAKE_BUILD_PARALLEL_LEVEL}"
elif [ -n "${COLAB_RELEASE_TAG:-}" ]; then
  BUILD_JOBS="$(nproc)"
else
  BUILD_JOBS="2"
fi

export DEBIAN_FRONTEND=noninteractive
echo "=== [1/4] Installing Ubuntu C++ build prerequisites ==="
apt-get update
apt-get install -y \
  build-essential cmake ninja-build pkg-config git curl \
  libboost-dev libconcurrentqueue-dev nlohmann-json3-dev libsqlite3-dev \
  libssl-dev libcurl4-openssl-dev zlib1g-dev libblosc-dev \
  liblz4-dev libzstd-dev libopencv-dev libtiff-dev libpng-dev libjpeg-dev \
  python3-dev python3-venv python3-pip

if apt-cache show libblosc2-dev >/dev/null 2>&1; then
  apt-get install -y libblosc2-dev || true
fi

export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:/usr/local/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
if ! pkg-config --atleast-version=2.13 blosc2 2>/dev/null; then
  echo "=== Building c-blosc2 v2.15.2 into /usr/local (missing or < 2.13) ==="
  BLOSC2_SRC="/tmp/c-blosc2-src"
  BLOSC2_BLD="/tmp/c-blosc2-build"
  rm -rf "${BLOSC2_SRC}" "${BLOSC2_BLD}"
  git clone --depth 1 --branch v2.15.2 https://github.com/Blosc/c-blosc2.git "${BLOSC2_SRC}"
  cmake -S "${BLOSC2_SRC}" -B "${BLOSC2_BLD}" -G Ninja \
    -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF \
    -DPREFER_EXTERNAL_ZLIB=ON -DPREFER_EXTERNAL_ZSTD=ON -DPREFER_EXTERNAL_LZ4=ON \
    -DCMAKE_INSTALL_PREFIX=/usr/local
  cmake --build "${BLOSC2_BLD}" -j"${BUILD_JOBS}"
  cmake --install "${BLOSC2_BLD}"
  ldconfig
  rm -rf "${BLOSC2_SRC}" "${BLOSC2_BLD}"
fi
pkg-config --modversion blosc2

echo "=== [2/4] Ensuring uv is installed ==="
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "=== [3/4] Shallow sparse-fetching ScrollPrize/villa @ ${VILLA_COMMIT} ==="
mkdir -p "${VILLA_ROOT}"
if [ ! -d "${VILLA_ROOT}/villa/.git" ]; then
  git -C "${VILLA_ROOT}" init villa
  git -C "${VILLA_ROOT}/villa" config core.autocrlf false
  git -C "${VILLA_ROOT}/villa" remote add origin https://github.com/ScrollPrize/villa.git
  git -C "${VILLA_ROOT}/villa" sparse-checkout init --cone
  git -C "${VILLA_ROOT}/villa" sparse-checkout set spiral-fitting vc_object_store vc_reader
  git -C "${VILLA_ROOT}/villa" fetch --depth 1 --filter=blob:none origin "${VILLA_COMMIT}"
  git -C "${VILLA_ROOT}/villa" checkout --detach FETCH_HEAD
fi
git -C "${VILLA_ROOT}/villa" rev-parse HEAD

echo "=== [4/4] Building vc_reader + vc_object_store + vc_spiral (-j${BUILD_JOBS}) ==="
cd "${VILLA_ROOT}/villa/spiral-fitting"
export CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS}"
export UV_CONCURRENT_BUILDS=1
export MAKEFLAGS="-j${BUILD_JOBS}"
export SKBUILD_BUILD_OPTIONS="-j${BUILD_JOBS}"
export SKBUILD_BUILD_TOOL_ARGS="-j${BUILD_JOBS}"
# nvcc is not required: PyTorch bundles CUDA 12.8 runtime + Triton 3.6.
export CMAKE_ARGS="-DVC_READER_ENABLE_CUDA=OFF"

uv venv --python 3.14 .venv

DEFAULT_IDX_ARGS=()
if [ -n "${UV_DEFAULT_INDEX:-}" ]; then
  DEFAULT_IDX_ARGS=(--default-index "${UV_DEFAULT_INDEX}")
fi
PYTORCH_IDX="${UV_PYTORCH_INDEX:-https://download.pytorch.org/whl/cu128/}"

uv pip install --python .venv/bin/python \
  "${DEFAULT_IDX_ARGS[@]}" \
  --extra-index-url "${PYTORCH_IDX}" \
  --index-strategy unsafe-best-match \
  "torch==2.11.0+cu128"

# Build sequentially to bound peak compiler RAM on laptops/WSL2.
for pkg in ../vc_reader ../vc_object_store .; do
  uv pip install --python .venv/bin/python \
    "${DEFAULT_IDX_ARGS[@]}" \
    --extra-index-url "${PYTORCH_IDX}" \
    --index-strategy unsafe-best-match \
    -e "${pkg}"
done
uv pip install --python .venv/bin/python "${DEFAULT_IDX_ARGS[@]}" pytest

echo "=== Verifying imports and official smoke tests ==="
.venv/bin/python -c "import torch, triton, vc_object_store, vc_reader, vc_spiral.spiral_sampling, vc_spiral.track_crossings; print('OK:', torch.__version__, 'triton:', triton.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
AGENTS_AGENT_MODE=1 PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_cuda_startup.py tests/test_object_store_inputs.py
echo "=== DONE: villa P2 build ready at ${VILLA_ROOT}/villa ==="
