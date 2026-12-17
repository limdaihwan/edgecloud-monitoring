"""Lightweight TCN autoencoder (paper, Section 2.2). Requires PyTorch (``pip install .[ml]``)."""
import os
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as e:  # pragma: no cover
    raise ImportError("v2h_edgecloud.detector needs PyTorch: pip install 'v2h-edgecloud[ml]'") from e

W = 60      # window length (s) for the V2H fault study
C = 16      # 12 raw channels + 4 residuals
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), 'models', 'tcnae_v2h.pt')


class Block(nn.Module):
    """Dilated residual causal convolution block."""

    def __init__(self, cin, cout, d):
        super().__init__(); self.p = 2 * d
        self.c1 = nn.Conv1d(cin, cout, 3, dilation=d); self.c2 = nn.Conv1d(cout, cout, 3, dilation=d)
        self.act = nn.LeakyReLU(0.2); self.drop = nn.Dropout1d(0.1); self.res = nn.Conv1d(cin, cout, 1)

    def forward(self, x):
        y = self.drop(self.act(self.c1(nn.functional.pad(x, (self.p, 0)))))
        y = self.drop(self.act(self.c2(nn.functional.pad(y, (self.p, 0)))))
        return self.act(y + self.res(x))


class TCNAE(nn.Module):
    """Encoder 64/32/16 channels, kernel 3, dilations 1/2/4, 16-d bottleneck; mirrored decoder."""

    def __init__(self, channels=C, window=W):
        super().__init__()
        self.window = window
        self.enc = nn.Sequential(Block(channels, 64, 1), Block(64, 32, 2), Block(32, 16, 4))
        self.z = nn.Linear(16 * window, 16); self.up = nn.Linear(16, 16 * window)
        self.dec = nn.Sequential(nn.ConvTranspose1d(16, 32, 3, padding=1), nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(32, 64, 3, padding=1), nn.LeakyReLU(0.2),
                                 nn.ConvTranspose1d(64, channels, 3, padding=1))

    def forward(self, x):  # x: B x W x C
        h = self.enc(x.transpose(1, 2)).flatten(1)
        y = self.dec(self.up(self.z(h)).view(-1, 16, self.window))
        return y.transpose(1, 2)


def windows(X, stride=1, w=W):
    return np.lib.stride_tricks.sliding_window_view(X, (w, X.shape[1]))[::stride, 0]


def score_series(model, Xn, w=W, batch=2048):
    """Squared reconstruction error (Eq. 1) for every window ending at each index; NaN before W-1."""
    wins = torch.tensor(windows(Xn, w=w).copy(), dtype=torch.float32)
    out = []
    model.eval()
    with torch.no_grad():
        for b in range(0, len(wins), batch):
            xb = wins[b:b + batch]; out.append(((model(xb) - xb) ** 2).sum((1, 2)).numpy())
    s = np.full(len(Xn), np.nan); s[w - 1:] = np.concatenate(out)
    return s


def train(model, windows_array, epochs=50, batch=64, lr=1e-3, weight_decay=1e-4, log=print):
    """FP32 training with AdamW and cosine annealing (paper settings)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    data = torch.tensor(np.asarray(windows_array, np.float32))
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(data)); tot = 0
        for b in range(0, len(data), batch):
            xb = data[perm[b:b + batch]]; loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(xb)
        sched.step()
        if log and ep % 10 == 0:
            log(f'epoch {ep}: loss {tot / len(data):.6f}')
    model.eval()
    return model


def load_pretrained(path=DEFAULT_WEIGHTS):
    m = TCNAE(); m.load_state_dict(torch.load(path, map_location='cpu')); m.eval()
    return m


def export_onnx(model, path, w=W, c=C):
    """Export for INT8 post-training quantization with TensorRT or ONNX Runtime (XNNPACK)."""
    dummy = torch.zeros(1, w, c)
    torch.onnx.export(model, dummy, path, input_names=['window'], output_names=['reconstruction'],
                      dynamic_axes={'window': {0: 'batch'}, 'reconstruction': {0: 'batch'}}, opset_version=17)
    return path
