#!/bin/bash

# up.sh - Project setup script
# Usage: ./up.sh

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Error handling function
error_exit() {
    echo -e "${RED}ERROR: $1${NC}" >&2
    exit 1
}

# Success message
success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Warning message
warn() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

echo " Starting project setup..."

# --- (1) System Prerequisite: Python 3.11+ Check ---
echo " Checking host Python environment..."

if command -v python3 &> /dev/null; then
    HOST_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    if python3 -c "import sys; exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
        success "Host Python $HOST_VER detected (meets requirements)."
    else
        warn "Host Python ($HOST_VER) is older than 3.11. uv will provision an isolated 3.12 environment."
    fi
else
    warn "python3 not found on host. uv will attempt to provision it."
fi

# --- (2) Check/Install uv ---
if ! command -v uv &> /dev/null; then
    warn "uv not found. Installing uv locally..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.cargo/env
fi
success "uv detected"

# --- (3) Detect OS/Arch & Set Environment ---
OS_TYPE="$(uname -s)"
ARCH_TYPE="$(uname -m)"
echo "  Detected: $OS_TYPE ($ARCH_TYPE)"

if [[ "$OS_TYPE" == "Darwin" ]]; then
    # macOS Logic: Set paths for Homebrew-installed OpenBLAS
    echo " Configuring macOS build paths..."
    # Using 'brew --prefix' ensures we don't hardcode paths [cite: 17]
    OPENBLAS_PATH=$(brew --prefix openblas 2>/dev/null || echo "/opt/homebrew/opt/openblas")
    export LDFLAGS="-L${OPENBLAS_PATH}/lib"
    export CPPFLAGS="-I${OPENBLAS_PATH}/include"
    export PKG_CONFIG_PATH="${OPENBLAS_PATH}/lib/pkgconfig"

elif [[ "$OS_TYPE" == "Linux" ]]; then
    # Linux Logic: Ensure system dependencies are noted
    echo " Detected Linux environment."
    # Check for SWIG on Linux to prevent faiss-cpu failures [cite: 11]
    if ! command -v swig &> /dev/null; then
        warn "SWIG is missing. On a fresh Linux machine, run:"
        echo " sudo apt update && sudo apt install -y swig libopenblas-dev build-essential"
    fi
fi

# --- (4) Create isolated environment with Python 3.12 ---
echo " Provisioning isolated Python 3.12 environment via uv..."
uv venv --python 3.12 .venv || error_exit "Failed to create .venv"
source .venv/bin/activate
success "Environment ready: $(python --version)"

# --- (5) Install Dependencies (Ultra-fast with uv) ---
echo "  Installing dependencies..."
if [ -f "requirements.txt" ]; then
    # Force binary wheels for faiss-cpu to avoid swig build errors
    uv pip install --only-binary :all: faiss-cpu || uv pip install faiss-cpu
    uv pip install -r requirements.txt
    success "Dependencies installed"
else
    error_exit "requirements.txt missing"
fi

# --- (6) Create data directory structure ---
echo "Creating data directories..."

DATA_DIRS=("data/raw" "data/processed" "data/index" "data/eval" "data/metrics")

for dir in "${DATA_DIRS[@]}"; do
    if [ -d "$dir" ]; then
        warn "Directory $dir already exists"
    else
        mkdir -p "$dir" || error_exit "Failed to create directory: $dir"
        success "Created $dir"
    fi
done

# --- (7) Print completion message with next steps ---
echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║                    Setup Complete!                         ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Next steps:"
echo "  1. Activate the virtual environment:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Verify installation:"
echo "     python --version"
echo ""
echo "  3. Your data directories are ready at:"
echo "     - data/raw        (raw input data)"
echo "     - data/processed  (cleaned/transformed data)"
echo "     - data/index      (index files)"
echo "     - data/eval       (evaluation data)"
echo "     - data/metrics    (metrics and results)"
echo ""
echo "  4. Start developing!"
echo ""

echo "Checking for sample corpus..."

if [ ! -f "data/raw/corpus_downloaded.flag" ]; then
    echo "Downloading sample corpus (300 docs)..."
    uv run scripts/download_corpus.py || error_exit "Failed to download corpus"
    touch data/raw/corpus_downloaded.flag
    success "Sample corpus downloaded"
else
    success "Sample corpus already present"
fi

echo "Processing corpus into JSONL..."

export PYTHONPATH="${PYTHONPATH:-}$(pwd)/backend"

if [ ! -f "data/processed/docs.jsonl" ]; then
    echo "Running data ingestion..."
    uv run -m app.ingest --input data/raw --out data/processed || error_exit "Ingest failed"
    success "Data ingestion complete"
else
    success "Processed data already exists"
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "Patching macOS OpenMP conflict to prevent Segmentation Fault..."
    # Allow the duplicate library to exist without crashing
    export KMP_DUPLICATE_LIB_OK=TRUE
    # Force single-threaded execution for FAISS/Torch to avoid memory collisions
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
fi

if [ ! -f "data/index/bm25/bm25_model.pkl" ]; then
    echo "Starting Indexing Phase..."
    python -m app.index --input data/processed/docs.jsonl
fi

echo "Starting services..."

# if [ -d ".git" ]; then
#     export GIT_COMMIT=$(git rev-parse --short HEAD)
#     echo "📌 Current Commit Hash: $GIT_COMMIT"
# else
#     export GIT_COMMIT="no-git-repo"
# fi

# uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload &
# BACKEND_PID=$!
# success "Backend started on http://localhost:8000 (PID: $BACKEND_PID)"

# # Capture the hash specifically into a local variable first
# GIT_HASH=$(git rev-parse --short HEAD 2>/dev/null || echo "no-git-repo")
# echo "📌 Injecting Commit Hash: $GIT_HASH"

# # Set PYTHONPATH and GIT_COMMIT directly in the execution line
# PYTHONPATH="${PYTHONPATH:-}:$(pwd)/backend" \
# GIT_COMMIT="$GIT_HASH" \
# uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload &
# BACKEND_PID=$!
# success "Backend started on http://localhost:8000 (PID: $BACKEND_PID)"

# 1. Capture the latest hash
GIT_HASH=$(git rev-parse --short HEAD 2>/dev/null || echo "no-git-repo")

# 2. Write it to a .env file in the backend directory
# This ensures uvicorn reloads see the change immediately
echo "GIT_COMMIT=$GIT_HASH" > backend/.env
echo "✅ Commit hash $GIT_HASH written to backend/.env"

# 3. Start uvicorn
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/backend"
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
success "Backend started on http://localhost:8000 (PID: $BACKEND_PID)"