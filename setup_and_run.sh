#!/bin/bash
# ══════════════════════════════════════════════════════════════
# MedScribe AI — AMD MI300X Setup & Training Script
# Run this on the AMD VM via SSH inside tmux
# ══════════════════════════════════════════════════════════════

set -e  # Exit on error

echo "════════════════════════════════════════════════════════"
echo "  MedScribe AI — MI300X Setup"
echo "  GPU: 1x MI300X (192GB VRAM)"
echo "════════════════════════════════════════════════════════"

# ── Step 0: Check GPU ──
echo ""
echo "🔍 Step 0: Checking GPU..."
rocm-smi || echo "⚠️  rocm-smi not found, checking alternative..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'ROCm available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')" 2>/dev/null || echo "PyTorch not installed yet"

# ── Step 1: Install Dependencies ──
echo ""
echo "📦 Step 1: Installing dependencies..."

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with ROCm (if not pre-installed)
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || {
    echo "Installing PyTorch with ROCm..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
}

# Install core ML packages
pip install --upgrade \
    transformers>=4.44.0 \
    accelerate>=0.30.0 \
    datasets>=2.19.0 \
    huggingface_hub>=0.23.0 \
    trl>=0.9.0 \
    peft>=0.11.0 \
    bitsandbytes>=0.43.0 \
    scikit-learn>=1.4.0 \
    tqdm pandas

# Try installing Unsloth (has ROCm support)
echo "📦 Installing Unsloth..."
pip install unsloth 2>/dev/null || {
    echo "⚠️  Standard unsloth install failed, trying from source..."
    pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" 2>/dev/null || {
        echo "⚠️  Unsloth install failed — will use standard PEFT/TRL fallback"
    }
}

# Verify GPU
echo ""
echo "🔍 Verifying GPU setup..."
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA/ROCm available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print('❌ NO GPU DETECTED — training will be very slow!')
"

echo ""
echo "✅ Setup complete! Now run: python3 medscribe_train.py"
