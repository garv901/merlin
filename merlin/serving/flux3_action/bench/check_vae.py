"""CPU checks of the serving VAE encoder against BFL's video_vae.py (NATTEN replaced by a brute-force stand-in).

A. The single-frame shortcut is exact: BFL's default encode (frame repeated to a 45-frame clip, latent 0)
   vs BFL's ``encode_frame``, in FP32 on a small crop (45 frames at full size would not fit a dense mask).
B. ``engine.vae.Encoder`` vs BFL ``encode_frame`` on a full 544x736 DROID-like canvas, FP32 and BF16.

usage: python -I check_vae.py BFL_SRC NATTEN_STUB MERLIN_ROOT VAE_PATH
"""
import sys
import time

bfl, stub, serve, vae_path = sys.argv[1:5]
sys.path[:0] = [bfl, stub, serve]

import torch  # noqa: E402

torch.set_num_threads(12)
from flux_action.models.video_vae import load_video_vae  # noqa: E402

from merlin.serving.flux3_action.engine.vae import load_encoder  # noqa: E402


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


ref = load_video_vae(vae_path, "cpu")  # BF16, as served
torch.manual_seed(0)
# A smooth random "image" so the latent is not just noise statistics.
img = torch.nn.functional.interpolate(torch.rand(1, 3, 17, 23), size=(544, 736), mode="bilinear").clamp(0, 1)
img = img[0] * 2 - 1

with torch.inference_mode():
    # ---- A: 45-frame encode vs single frame, FP32, 64x96 crop
    ref32 = ref.module.float()
    crop = img[:, :64, :96]
    t = time.perf_counter()
    z45 = ref.encode(crop[None, :, None].float())          # pads 1 -> 45 frames, keeps latent 0
    z1 = ref.encode_frame(crop[None].float())
    print(f"A  45-frame vs single-frame latent (FP32, 64x96): rel {rel(z1, z45):.2e}  shape {tuple(z45.shape)}"
          f"  ({time.perf_counter() - t:.0f} s)")

    # ---- B: serving encoder vs BFL encode_frame, full canvas
    ours = load_encoder(vae_path)
    for dtype in (torch.float32, torch.bfloat16):
        ref.module.to(dtype)
        ours.to(dtype)
        t = time.perf_counter()
        zr = ref.encode_frame(img[None].to(dtype))[0, :, 0, :17, :20]          # (96, 17, 20)
        zr = zr.reshape(96, -1).T
        t1 = time.perf_counter()
        zo = ours(img.to(dtype))
        print(f"B  serving encoder vs BFL encode_frame ({dtype}): rel {rel(zo, zr):.2e}  "
              f"max abs {float((zo.float() - zr.float()).abs().max()):.3g}  latent std {float(zr.float().std()):.3f}"
              f"  (BFL {t1 - t:.0f} s, ours {time.perf_counter() - t1:.0f} s)")
        if dtype == torch.float32:
            z32 = zr
    print(f"B  BF16 BFL vs FP32 BFL (the BF16 noise floor): rel {rel(zr, z32):.2e}")
