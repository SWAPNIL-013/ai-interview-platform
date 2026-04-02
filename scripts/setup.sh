#!/usr/bin/env bash
# scripts/setup.sh — One-command project bootstrap
# Usage: chmod +x scripts/setup.sh && ./scripts/setup.sh

set -e
echo "=============================================="
echo " AI Interview Platform — Setup"
echo "=============================================="

# 1. Create virtual environment
echo ""
echo "[1/4] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
echo ""
echo "[2/4] Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# 3. Copy .env
echo ""
echo "[3/4] Setting up environment file..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "  ⚠️  .env created — PLEASE SET your OPENAI_API_KEY in .env before running!"
else
    echo "  .env already exists — skipping"
fi

# 4. Pre-download embeddings model
echo ""
echo "[4/4] Pre-downloading local embedding model (all-MiniLM-L6-v2)..."
python3 -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
print('  ✅ Embedding model ready')
" || echo "  ⚠️  Could not pre-download model — will download on first run"

echo ""
echo "=============================================="
echo " Setup Complete!"
echo "=============================================="
echo ""
echo " Next steps:"
echo "  1. Edit .env and set OPENAI_API_KEY"
echo "  2. Start backend:  uvicorn backend.main:app --reload"
echo "  3. Start frontend: streamlit run frontend/streamlit_app.py"
echo "  4. Open: http://localhost:8501"
echo ""
