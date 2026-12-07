"""Per-layer attention score maxima on real weights and inputs vs the kernel's static softmax offset.

The NKI kernel subtracts B = sqrt(hd) * max|q_norm| * max|k_norm| (a bound on |q.k|/sqrt(hd)) instead of
the row max. Runs the MegaBench CPU reference (BF16) with real weights on a golden fixture's real
context / latent, records max(q.k)/sqrt(hd) per attention call, and prints both per layer.

usage: python -I score_calib.py   (inside docker/run.sh; reads /results/parity/golden_0_bfloat16.npz)
"""
import json
import math
import sys

sys.path[:0] = ["/merlin", "/merlin/merlin/serving/flux3_action/megakernel/reference"]
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(12)
from types import SimpleNamespace  # noqa: E402

from megabench.tasks import flux3_action as fa  # noqa: E402

from merlin.serving.flux3_action.engine import engine as E  # noqa: E402
from merlin.serving.flux3_action.engine.weights import load_dit  # noqa: E402

case = SimpleNamespace(**json.load(open(E.MEGAKERNEL_DIR + "/case.json")))
v = load_dit("/weights/flux-3-action-droid/model.safetensors")
g = np.load("/results/parity/golden_0_bfloat16.npz")
seed = json.load(open("/results/parity/golden.json"))[0]["seed"]
state = torch.as_tensor(g["state"]).float().clone()
state[-1] = 1 - state[-1]
vn, an = E.request_noise(seed)
v |= {"text": torch.as_tensor(g["ctx"]).bfloat16(), "null_text": torch.as_tensor(g["null_ctx"]).bfloat16(),
      "video_cond": torch.as_tensor(g["video_cond"]).bfloat16(), "state": state, "video_noise": vn, "action_noise": an}

calls = []
orig_attention = fa.attention


def recording_attention(q, k, vv):
    # q, k: (L, heads, hd) after norm + rope
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
    calls.append(float(s.max()))
    return orig_attention(q, k, vv)


fa.attention = recording_attention
with torch.no_grad():
    out = fa.reference(case, v)
acts = (out["actions"].float().numpy()).copy()
acts[:, -1] = 1 - acts[:, -1]
print("CPU reference actions finite:", bool(np.isfinite(acts).all()),
      " rel vs BFL bf16 golden", float(np.linalg.norm(acts - g["actions"]) / np.linalg.norm(g["actions"])))

# call order per DiT pass: mode depth-major (5 depths x 5 streams), then 28 joint layers; 8 passes
S, MD, J = 5, case.params["mode_depth"], case.params["single_depth"]
per_pass = S * MD + J
calls = np.asarray(calls).reshape(-1, per_pass)
mx = calls.max(0)
bound = []
for d in range(MD):
    for i in range(S):
        bound.append(math.sqrt(128) * float(v["mode_q_norm"][i, d].float().abs().max()) * float(v["mode_k_norm"][i, d].float().abs().max()))
for l in range(J):
    bound.append(math.sqrt(128) * float(v["single_q_norm"][l].float().abs().max()) * float(v["single_k_norm"][l].float().abs().max()))
names = [f"mode d{d} {fa.STREAMS[i]}" for d in range(MD) for i in range(S)] + [f"joint {l}" for l in range(J)]
print(f"{'layer':22s} {'max score':>10s} {'bound B':>10s} {'B - max':>10s}")
for n, m, b in zip(names, mx, bound):
    flag = "  <-- exp underflows (B - max > 87)" if b - m > 87 else ""
    print(f"{n:22s} {m:10.1f} {b:10.1f} {b - m:10.1f}{flag}")
json.dump({"names": names, "max_score": mx.tolist(), "bound": bound}, open("/results/parity/score_calib.json", "w"))
