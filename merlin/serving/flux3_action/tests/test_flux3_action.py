"""CPU checks for the FLUX 3 Action serving stack (no Trainium, no weights needed)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MK = ROOT / "megakernel"


def test_megakernel_files_and_syntax() -> None:
    for name in ("submission.py", "case.json", "TASK.md", "flux3_step.py", "flux3_block.py", "flux3_kernel.py",
                 "flux3_consts.py"):
        assert (MK / name).is_file(), name
    case = json.loads((MK / "case.json").read_text())
    assert case["id"] == "wam-chunk-step-flux3-action-7b-droid-trn2-nc1"
    assert case["params"]["text_tokens"] == 80 and case["params"]["denoise_steps"] == 4
    tree = ast.parse((MK / "submission.py").read_text())
    assert "build" in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for p in sorted(ROOT.rglob("*.py")):
        ast.parse(p.read_text(), filename=str(p))


def test_softmax_offset_cap_present() -> None:
    """Real DROID weights need the capped softmax offset (joint layer 23 would give 0/0 = NaN)."""
    src = (MK / "flux3_block.py").read_text()
    assert "SOFTMAX_OFFSET_CAP" in src and "op0=nl.maximum, operand0=-SOFTMAX_OFFSET_CAP" in src


torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT.parents[2]))
sys.path.insert(0, str(ROOT / "bench" / "natten_stub"))


@pytest.mark.parametrize("shape", [(17, 23, 2, 16), (12, 9, 1, 8), (6, 5, 2, 8)])
def test_neighborhood_attention_matches_natten_rule(shape) -> None:
    """Gather and banded NA vs the brute-force NATTEN-rule stand-in (independent implementation)."""
    from natten.functional import na2d

    from merlin.serving.flux3_action.engine import vae as V

    torch.manual_seed(0)
    q, k, v = (torch.randn(*shape) for _ in range(3))
    ref = na2d(q[None], k[None], v[None], kernel_size=[5, 5])[0]
    for impl in (V.neighborhood_attention_2d, V.neighborhood_attention_2d_banded):
        out = impl(q, k, v)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), impl.__name__


def test_request_noise_layout_and_determinism() -> None:
    from merlin.serving.flux3_action.engine import engine as E

    v1, a1 = E.request_noise(7)
    v2, a2 = E.request_noise(7)
    assert v1.shape == (8 * 17 * 20, 96) and a1.shape == (32, 8)
    assert torch.equal(v1, v2) and torch.equal(a1, a2)
    # BFL policy._sample: one generator, video noise (1, 96, 8, 17, 20) then action noise (1, 8, 32)
    g = torch.Generator().manual_seed(7)
    video = torch.randn(1, 96, 8, 17, 20, generator=g)
    action = torch.randn(1, 8, 32, generator=g)
    assert torch.equal(v1, video[0].reshape(96, -1).T) and torch.equal(a1, action[0].T)


def test_pad_composite_matches_reflect_canvas() -> None:
    import numpy as np

    from merlin.serving.flux3_action.engine import engine as E

    img = (np.arange(540 * 640 * 3) % 251).astype(np.uint8).reshape(540, 640, 3)
    canvas = E.pad_composite(img)
    assert canvas.shape == (3, 544, 736) and canvas.dtype == torch.bfloat16
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
    ref = torch.nn.functional.pad(x[None], (0, 96, 0, 4), mode="reflect")[0] * 2 - 1
    assert torch.allclose(canvas.float(), ref, atol=1e-2)


def test_server_observation_parsing() -> None:
    import numpy as np

    from merlin.serving.flux3_action.engine import server as S

    obs = {"observation/image": np.zeros((540, 640, 3), np.uint8),
           "observation/joint_position": np.ones((2, 7), np.float32),
           "observation/gripper_position": np.float32(0.25), "prompt": "pick up the cup"}
    image, state, prompt = S.observation(S.unpackb(S.packb(obs)))
    assert image.shape == (540, 640, 3) and state.tolist() == [1.0] * 7 + [0.25] and prompt == "pick up the cup"
    views = {k: np.zeros((360, 640, 3), np.uint8) for k in S.VIEW_KEYS}
    image, _, _ = S.observation({**views, "observation/joint_position": np.zeros(7, np.float32),
                                 "observation/gripper_position": np.zeros(1, np.float32)})
    assert image.shape == (540, 640, 3)
