"""The U-Net used by both flow-map models (same code as in training, so the saved weights load unchanged).

Input: 6 blade maps on the 256 x 64 grid (sdf, wall mask, normals y/z, grid coordinates y/z).
Condition: the 10 input numbers (+ the height for the 3D model), fed to every block by FiLM (scale and shift of each channel).
Output: 5 flow maps (pressure, temperature, density, speed, Mach), scaled.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMBlock(nn.Module):
    """Conv-norm-GELU x2; the condition vector scales and shifts every channel (FiLM)."""

    def __init__(self, cin, cout, cdim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.film = nn.Linear(cdim, 2 * cout)

    def forward(self, x, c):
        g, b = self.film(c).chunk(2, dim=1)
        x = F.gelu(self.n1(self.c1(x)))
        x = self.n2(self.c2(x)) * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return F.gelu(x)


class UNet(nn.Module):
    def __init__(self, cin=6, cout=5, ncond=10, width=32, levels=4):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(ncond, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        ch = [width * 2 ** i for i in range(levels)]
        self.down = nn.ModuleList()
        prev = cin
        for c in ch:
            self.down.append(FiLMBlock(prev, c, 128))
            prev = c
        self.mid = FiLMBlock(ch[-1], ch[-1] * 2, 128)
        self.up_t = nn.ModuleList()
        self.up = nn.ModuleList()
        prev = ch[-1] * 2
        for c in reversed(ch):
            self.up_t.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.up.append(FiLMBlock(2 * c, c, 128))
            prev = c
        self.head = nn.Conv2d(ch[0], cout, 1)

    def forward(self, x, c):
        c = self.cond(c)
        skips = []
        for blk in self.down:
            x = blk(x, c)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x, c)
        for t, blk, s in zip(self.up_t, self.up, reversed(skips)):
            x = blk(torch.cat([t(x), s], 1), c)
        return self.head(x)
