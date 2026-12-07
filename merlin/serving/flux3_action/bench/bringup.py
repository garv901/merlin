"""Bring the engine up on one NeuronCore: VAE device-vs-CPU parity, warm-up, per-stage timings."""
import sys
import time

sys.path.insert(0, "/merlin")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from merlin.serving.flux3_action.engine import engine as E  # noqa: E402
from merlin.serving.flux3_action.engine.vae import load_encoder  # noqa: E402

t0 = time.perf_counter()
eng = E.Engine(dit_path="/weights/flux-3-action-droid/model.safetensors",
               vae_path="/weights/flux-3-action-base/video_vae.safetensors",
               text_dir="/weights/flux-3-action-base/text_encoder", text_threads=8)
print(f"init {time.perf_counter() - t0:.0f} s", flush=True)

rng = np.random.default_rng(0)
img = (rng.random((17, 20, 3)) * 255).astype(np.uint8).repeat(32, 0).repeat(32, 1)[:540, :640]
canvas = E.pad_composite(img)
t0 = time.perf_counter()
dev = eng.vae(canvas.to(eng.device)).float().cpu()
print(f"VAE first call (compile) {time.perf_counter() - t0:.0f} s", flush=True)
cpu = load_encoder("/weights/flux-3-action-base/video_vae.safetensors").float()(canvas.float())
print(f"VAE device(BF16) vs CPU(FP32) rel {float((dev - cpu).norm() / cpu.norm()):.2e}", flush=True)

t0 = time.perf_counter()
w = eng.warmup(n=1)
print(f"first request (DiT compile) {time.perf_counter() - t0:.0f} s  {w[0].stages_ms}", flush=True)
state = np.array([0.1, -0.5, 0.0, -2.0, 0.0, 1.7, 0.8, 0.2], dtype=np.float32)
for i in range(5):
    acts, tm = eng.infer(img, state, "put the marker in the cup", seed=i)
    print(f"req {i}: total {tm.total():7.1f} ms  " + "  ".join(f"{k} {v:.1f}" for k, v in tm.stages_ms.items())
          + f"  hit={tm.text_cache_hit}  a0={np.round(acts[0], 3).tolist()}", flush=True)
for i in range(3):
    t0 = time.perf_counter()
    acts, tm = eng.infer(img, state, "put the marker in the cup", seed=i, sync_stages=False)
    print(f"unsynced req {i}: wall {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
print("text encode s:", [round(s, 2) for s in eng.text.encode_seconds])
