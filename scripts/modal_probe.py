"""Probe Modal: token valid? GPU availability and credit estimate."""
import os
import modal

os.environ.setdefault("MODAL_CONFIG_PATH", "/tmp/modalcfg/config.toml")

try:
    app = modal.App("aegis-probe")

    @app.function(gpu="T4", timeout=60)
    def probe_gpu():
        import torch
        return {
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
                       if torch.cuda.is_available() else 0,
            "cpu_cores": os.cpu_count(),
        }

    with app.run():
        info = probe_gpu.local() if False else None
        # remote run
        import subprocess
        with modal.enable_output():
            with app.run():
                res = probe_gpu.remote()
        print("GPU PROBE:", res)
except Exception as e:
    print("MODAL ERROR:", type(e).__name__, str(e)[:500])
