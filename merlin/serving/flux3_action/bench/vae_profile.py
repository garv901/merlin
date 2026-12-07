"""Time the VAE encoder stage by stage on the NeuronCore (each feature module compiled on its own)."""
import sys
import time

sys.path.insert(0, "/merlin")
import torch  # noqa: E402

from merlin.serving.flux3_action.engine import vae as V  # noqa: E402

impl = sys.argv[1] if len(sys.argv) > 1 else "banded"
V.NA = impl
dev = "neuron:0"
enc = V.load_encoder("/weights/flux-3-action-base/video_vae.safetensors").to(dev)
x = torch.zeros(3, 544, 736, dtype=torch.bfloat16).to(dev)


def timed(f, *a, n=10):
    y = f(*a)
    torch.neuron.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        y = f(*a)
    torch.neuron.synchronize()
    return y, (time.perf_counter() - t) / n * 1e3


with torch.no_grad():
    mods = [("patch_embed", enc.patch_embed)] + [(f"features.{i}:{type(m).__name__}", m) for i, m in enumerate(enc.features)]
    total = 0.0
    h = x
    for name, m in mods:
        c = torch.compile(m, backend="neuron", fullgraph=True, dynamic=False)
        h, ms = timed(c, h)
        total += ms
        print(f"{name:32s} {tuple(h.shape)!s:20s} {ms:7.2f} ms", flush=True)
    print(f"sum of stages {total:.1f} ms", flush=True)
    whole = torch.compile(enc, backend="neuron", fullgraph=True, dynamic=False)
    _, ms = timed(whole, x)
    print(f"whole encoder {ms:.1f} ms", flush=True)
