"""Small residual policy/value network (AlphaZero-style)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import H, W


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class Net(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 6):
        super().__init__()
        self.cfg = dict(channels=channels, blocks=blocks)
        self.stem = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * H * W, W)
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc1 = nn.Linear(H * W, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.body(self.stem(x))
        p = self.p_fc(self.p_conv(x).flatten(1))
        v = torch.tanh(self.v_fc2(F.relu(self.v_fc1(self.v_conv(x).flatten(1)))))
        return p, v.squeeze(1)


@torch.no_grad()
def infer(net, batch, legal):
    """batch: (N,2,6,7) float32 np; legal: (N,7) bool np -> (priors np, values np)."""
    import numpy as np
    logits, v = net(torch.from_numpy(batch))
    logits = logits.numpy()
    logits[~legal] = -1e9
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    return p, v.numpy()


def save(net, path, **meta):
    torch.save({"cfg": net.cfg, "state": net.state_dict(), **meta}, path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(**ck["cfg"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck
