import subprocess
import sys

def check_gpu_suitability():
    print("=" * 60)
    print("   GPU SUITABILITY CHECK — VLM Fine-Tuning (SmolVLM)")
    print("=" * 60)

    # --- Check PyTorch + CUDA ---
    try:
        import torch
        print(f"\n✅ PyTorch version     : {torch.__version__}")
        cuda_available = torch.cuda.is_available()

        if not cuda_available:
            print("❌ CUDA               : Not available")
            print("\n⚠️  No CUDA GPU detected.")
            print("   You can still fine-tune SmolVLM-256M on CPU, but it will be slow.")
            print("   Recommended: Use Google Colab Free (T4 GPU) instead.")
            _check_cpu_fallback()
            return

        print(f"✅ CUDA version        : {torch.version.cuda}")
        print(f"✅ GPU count           : {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"\n--- GPU {i}: {props.name} ---")
            print(f"   VRAM               : {vram_gb:.2f} GB")
            print(f"   CUDA Capability    : {props.major}.{props.minor}")
            print(f"   Multiprocessors    : {props.multi_processor_count}")

            # BFloat16 support (needed for QLoRA)
            bf16_support = props.major >= 8
            print(f"   BFloat16 support   : {'✅ Yes' if bf16_support else '⚠️  No (will use float16)'}")

            # Suitability verdict
            print(f"\n   📊 Fine-Tuning Suitability:")
            if vram_gb >= 10:
                print(f"   ✅ Qwen2.5-VL-7B (QLoRA 4-bit) — COMFORTABLE")
                print(f"   ✅ SmolVLM-2B (QLoRA)           — EASY")
                print(f"   ✅ SmolVLM-256M (QLoRA)         — VERY EASY")
            elif vram_gb >= 6:
                print(f"   ⚠️  Qwen2.5-VL-7B (QLoRA 4-bit) — TIGHT (batch_size=1 only)")
                print(f"   ✅ SmolVLM-2B (QLoRA)           — COMFORTABLE")
                print(f"   ✅ SmolVLM-256M (QLoRA)         — VERY EASY")
            elif vram_gb >= 4:
                print(f"   ❌ Qwen2.5-VL-7B               — NOT RECOMMENDED")
                print(f"   ⚠️  SmolVLM-2B (QLoRA 4-bit)    — TIGHT (use gradient checkpointing)")
                print(f"   ✅ SmolVLM-256M (QLoRA)         — COMFORTABLE")
            elif vram_gb >= 2:
                print(f"   ❌ Qwen2.5-VL-7B               — NOT SUPPORTED")
                print(f"   ❌ SmolVLM-2B                   — NOT SUPPORTED")
                print(f"   ✅ SmolVLM-256M (QLoRA 4-bit)   — POSSIBLE (batch_size=1)")
            else:
                print(f"   ❌ All models                   — NOT RECOMMENDED locally")
                print(f"   👉 Use Google Colab Free (T4, 15GB VRAM)")

        # Check available VRAM right now
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
        reserved  = torch.cuda.memory_reserved(0)  / (1024 ** 3)
        free      = vram_gb - reserved
        print(f"\n   💾 Current VRAM usage:")
        print(f"      Allocated          : {allocated:.2f} GB")
        print(f"      Reserved           : {reserved:.2f} GB")
        print(f"      Free (approx)      : {free:.2f} GB")

    except ImportError:
        print("❌ PyTorch is not installed.")
        print("   Install it from: https://pytorch.org/get-started/locally/")
        return

    # --- Check key libraries ---
    print("\n" + "=" * 60)
    print("   REQUIRED LIBRARIES CHECK")
    print("=" * 60)
    libs = {
        "transformers"    : ">=4.40",
        "peft"            : ">=0.10",
        "bitsandbytes"    : ">=0.43  (QLoRA 4-bit quantization)",
        "accelerate"      : ">=0.27",
        "trl"             : ">=0.8   (SFTTrainer)",
        "datasets"        : ">=2.18",
        "Pillow"          : "image loading",
    }
    all_ok = True
    for lib, note in libs.items():
        try:
            mod = __import__(lib.lower().replace("-", "_"))
            ver = getattr(mod, "__version__", "unknown")
            print(f"   ✅ {lib:<18} {ver}  ({note})")
        except ImportError:
            print(f"   ❌ {lib:<18} NOT INSTALLED  ({note})")
            all_ok = False

    if not all_ok:
        print("\n   👉 Install missing libs:")
        print("      pip install transformers peft bitsandbytes accelerate trl datasets Pillow")

    # --- Recommendation summary ---
    print("\n" + "=" * 60)
    print("   RECOMMENDATION")
    print("=" * 60)
    if cuda_available:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb >= 6:
            print("   🟢 You are good to fine-tune SmolVLM locally!")
            print("   Start with: SmolVLM-256M-Instruct for quick experiments,")
            print("   then scale to SmolVLM-2B once your dataset is ready.")
        elif vram_gb >= 2:
            print("   🟡 You can fine-tune SmolVLM-256M locally with QLoRA.")
            print("   Use: load_in_4bit=True, gradient_checkpointing=True, batch_size=1")
        else:
            print("   🔴 Use Google Colab Free (T4 GPU) — free and sufficient.")
            print("   Link: https://colab.research.google.com")
    print("=" * 60)


def _check_cpu_fallback():
    import platform, psutil
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    print(f"\n   💻 CPU Info:")
    print(f"      OS                 : {platform.system()} {platform.release()}")
    print(f"      CPU                : {platform.processor()[:60]}")
    print(f"      RAM                : {ram_gb:.1f} GB")
    if ram_gb >= 16:
        print(f"      SmolVLM-256M CPU   : ✅ Possible (will be slow, ~10–30 min/epoch)")
    else:
        print(f"      SmolVLM-256M CPU   : ⚠️  Possible but very slow")


if __name__ == "__main__":
    try:
        import psutil
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil", "-q"])
    check_gpu_suitability()
