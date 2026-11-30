"""Fold BatchNorm into the convolutions and write weights for the browser demo,
plus a parity fixture so tests can check JS inference against PyTorch."""
import base64
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from az.game import State  # noqa: E402
from az.model import load  # noqa: E402


def fold(conv, bn):
    w = conv.weight.detach().numpy().astype(np.float64)
    g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
    b = (bn.bias - bn.running_mean * bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
    return (w * g[:, None, None, None]).astype(np.float32), b.astype(np.float32)


def enc(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


def main(ckpt, out):
    net, ck = load(ckpt)
    t = {}
    t["stem.w"], t["stem.b"] = fold(net.stem[0], net.stem[1])
    for i, blk in enumerate(net.body):
        t[f"block{i}.c1.w"], t[f"block{i}.c1.b"] = fold(blk.c1, blk.b1)
        t[f"block{i}.c2.w"], t[f"block{i}.c2.b"] = fold(blk.c2, blk.b2)
    t["p_conv.w"], t["p_conv.b"] = fold(net.p_conv[0], net.p_conv[1])
    t["v_conv.w"], t["v_conv.b"] = fold(net.v_conv[0], net.v_conv[1])
    for name in ("p_fc", "v_fc1", "v_fc2"):
        lin = getattr(net, name)
        t[f"{name}.w"], t[f"{name}.b"] = lin.weight.detach().numpy(), lin.bias.detach().numpy()
    json.dump({"cfg": net.cfg, "ckpt": os.path.basename(ckpt), "tensors": {k: enc(v) for k, v in t.items()}},
              open(out, "w"))
    # parity fixture
    fx = []
    for seq in ["", "4", "4453", "44444", "3343545", "1234567123"]:
        s = State.from_moves(seq)
        with torch.no_grad():
            lg, v = net(torch.from_numpy(s.encode()[None]))
        fx.append({"moves": seq, "logits": lg[0].tolist(), "value": float(v[0])})
    json.dump(fx, open(os.path.join(os.path.dirname(out), "parity.json"), "w"))
    print("wrote", out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "web/weights.json")
