"""Per-block VAE timing for attention variants (stage 2: 34x46x1024, stage 3: 17x23x2048) + accuracy vs fp32."""
import sys, time
sys.path.insert(0, "/merlin")
import torch
from merlin.serving.flux3_action.engine import vae as V
dev = "neuron:0"
enc = V.load_encoder("/weights/flux-3-action-base/video_vae.safetensors")
torch.manual_seed(0)
for name, blk, shape in (("stage2", enc.features[4][0], (34, 46, 1024)), ("stage3", enc.features[8][0], (17, 23, 2048)), ("stage0", enc.features[0][0], (136, 184, 256))):
    x = torch.randn(*shape, dtype=torch.bfloat16)
    V.NA = "banded"
    with torch.no_grad():
        ref = blk.float()(x.float()); blk.to(torch.bfloat16)
        b = blk.to(dev); xd = x.to(dev)
        for impl in ("banded", "banded_bf16", "sdpa", "none"):
            V.NA = impl
            torch._dynamo.reset()
            try:
                c = torch.compile(b, backend="neuron", fullgraph=True, dynamic=False)
                y = c(xd); torch.neuron.synchronize()
                t = time.perf_counter()
                for _ in range(10): y = c(xd)
                torch.neuron.synchronize(); ms = (time.perf_counter() - t) / 10 * 1e3
                err = float((y.float().cpu() - ref).norm() / (ref - x.float()).norm())
                print(f"{name} {impl:12s} {ms:7.2f} ms  rel err of block update {err:.2e}", flush=True)
            except Exception as e:
                print(f"{name} {impl:12s} failed: {str(e)[:200]}", flush=True)
        blk.cpu()
