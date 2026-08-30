# Phase B — Local env setup. PowerShell.
# Pick ONE block depending on hardware.

# === Option 1: NVIDIA GPU (CUDA 12.1) ===
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# pip install ultralytics

# === Option 2: AMD GPU on Windows (DirectML) ===
# pip install torch-directml
# pip install ultralytics

# === Option 3: CPU only (slow, last resort) ===
# pip install torch torchvision
# pip install ultralytics

# === Common ===
pip install ultralytics albumentations numpy pillow pyyaml

# Verify
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())"
python -c "import ultralytics; ultralytics.checks()"
