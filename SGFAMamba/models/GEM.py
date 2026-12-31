import torch
import torch.nn as nn
import torch.nn.functional as F


class GenEnhance(nn.Module):
    def __init__(self, channels, groups=4):
        super().__init__()

        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.sig = nn.Sigmoid()
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, prior=None):
        b, c, h, w = x.shape

        xn = x.flatten(2)

        if prior is None:
            prior = x.mean(dim=1, keepdim=True)

        gate = self.sig(prior).flatten(2).transpose(1, 2)

        A = xn.transpose(1, 2) * gate / ((h * w) ** 0.5)

        sim = F.softmax(torch.matmul(xn, A), dim=-1)

        xw = torch.matmul(sim, xn)

        mask = self.sig(xw.reshape(b, c, h, w))

        return x * (1 + mask * self.weight + self.bias)


class LearnableBiasnn(nn.Module):
    def __init__(self, out_chn):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1))

    def forward(self, x):
        return x + self.bias


class SSI(nn.Module):
    def __init__(
        self,
        in_chn=128,
        dilation1=1,
        dilation2=3,
        dilation3=5,
        kernel_size=3,
        stride=1,
        padding='same'
    ):
        super().__init__()

        self.move = LearnableBiasnn(in_chn)
        self.norm0 = nn.LayerNorm(in_chn, eps=1e-5)
        self.norm1 = nn.LayerNorm(in_chn, eps=1e-5)
        self.block = GenEnhance(channels=in_chn, groups=4)

    def forward(self, x, prior=None):
        if prior is None:
            prior = x.mean(dim=1, keepdim=True)

        # [B, C, H, W] -> [B, H, W, C]
        x = self.norm0(x.permute(0, 2, 3, 1))

        # 恢复为 [B, C, H, W]，保持 H、W 顺序
        x = x.permute(0, 3, 1, 2).contiguous()

        x = self.move(x)
        x = self.block(x, prior=prior)

        # 输出归一化
        x = self.norm1(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()