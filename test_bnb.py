"""
test_bnb.py  —  Quick verification that bitsandbytes 4-bit works on this GPU.
Run: python test_bnb.py
"""
import sys
import torch

print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.version.cuda}")

if not torch.cuda.is_available():
    print("CUDA not available — cannot verify 4-bit on GPU.")
    sys.exit(1)

props = torch.cuda.get_device_properties(0)
print(f"GPU      : {props.name}  (CUDA {props.major}.{props.minor})")
print(f"VRAM     : {props.total_memory / 1024**3:.2f} GB")

if props.major < 5:
    print("WARNING: CUDA capability < 5.0 — bitsandbytes 4-bit not supported.")
    sys.exit(1)

if (props.major, props.minor) < (7, 0):
    print("WARNING: CUDA capability < 7.0 (Maxwell/Pascal). 4-bit INT8 kernel support is limited.")
    print("         Proceeding with test — if it fails, use --no-4bit flag in finetune.py.")

try:
    import bitsandbytes as bnb
    print(f"bitsandbytes version: {bnb.__version__}")
except ImportError:
    print("ERROR: bitsandbytes not installed. Run: pip install bitsandbytes")
    sys.exit(1)

# Try creating a small 4-bit linear layer as a smoke test
try:
    from bitsandbytes.nn import Linear4bit
    layer = Linear4bit(16, 16, bias=False).cuda()
    x = torch.randn(1, 16, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        _ = layer(x)
    print("4-bit linear layer test: PASSED")
except Exception as exc:
    print(f"4-bit linear layer test: FAILED — {exc}")
    print("Use --no-4bit flag in finetune.py to fall back to fp16.")
    sys.exit(1)

print("\nAll checks passed. Ready for 4-bit fine-tuning.")
