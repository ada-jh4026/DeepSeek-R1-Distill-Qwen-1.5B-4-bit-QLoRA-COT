"""Read-only environment report; does not download a model or modify drivers."""
import json
import os
from pathlib import Path
import shutil

from .common import environment


def main():
    info = environment()
    info["hf_home"] = os.getenv("HF_HOME", "NOT SET: default cache may fill C:")
    info["free_project_disk_gib"] = round(shutil.disk_usage(Path.cwd()).free / 2**30, 2)
    cache = os.getenv("HF_HOME")
    if cache and Path(cache).exists():
        info["free_cache_disk_gib"] = round(shutil.disk_usage(cache).free / 2**30, 2)
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_runtime"] = torch.version.cuda
        if info["cuda_available"]:
            free, total = torch.cuda.mem_get_info()
            info.update(gpu=torch.cuda.get_device_name(0), free_vram_gib=round(free / 2**30, 2),
                        total_vram_gib=round(total / 2**30, 2), bf16=torch.cuda.is_bf16_supported())
    except ImportError:
        info["cuda_available"] = False
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
