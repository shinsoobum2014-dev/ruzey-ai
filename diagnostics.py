from __future__ import annotations

import platform
import sys
import torch


def main():
    print("======================================")
    print("          RUZEY AI DIAGNOSTICS")
    print("======================================")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA runtime: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB")
    else:
        print("Device: CPU")
        print("Note: an integrated AMD Radeon GPU is not automatically supported by CUDA.")

    try:
        from ruzey.model import RuzeyConfig, RuzeyLanguageModel
        model = RuzeyLanguageModel(RuzeyConfig())
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"Default model parameters: {count:,}")
    except Exception as exc:
        print(f"Model import check failed: {type(exc).__name__}: {exc}")

    print("======================================")


if __name__ == "__main__":
    main()
