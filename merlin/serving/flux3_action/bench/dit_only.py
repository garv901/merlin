"""DiT kernel latency vs the joint transposed-stack depth (weights + VAE resident, as in serving)."""
import os, sys, time
sys.path.insert(0, "/merlin")
import numpy as np, torch
from merlin.serving.flux3_action.engine import engine as E
eng = E.Engine(dit_path="/weights/flux-3-action-droid/model.safetensors",
               vae_path="/weights/flux-3-action-base/video_vae.safetensors",
               text_dir="/weights/flux-3-action-base/text_encoder", text_threads=8)
img = np.zeros((540, 640, 3), np.uint8); st = np.zeros(8, np.float32)
t = time.perf_counter(); eng.infer(img, st, "warm", 0); print(f"first {time.perf_counter()-t:.0f} s", flush=True)
for i in range(8):
    a, tm = eng.infer(img, st, "warm", i)
    print(f"JSTACK={os.environ.get('FLUX3_JSTACK','20')} total {tm.total():.1f} ms " + " ".join(f"{k} {v:.1f}" for k, v in tm.stages_ms.items()), flush=True)
