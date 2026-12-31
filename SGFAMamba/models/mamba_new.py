import time
import math
from functools import partial
from typing import Optional, Callable, Any
import numpy as np
import torch
from math import ceil
from mamba_ssm import Mamba
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple
import selective_scan_cuda
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass
try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"



class SelectiveScan(torch.autograd.Function):

    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1):
        assert nrows in [1, 2, 3, 4], f"{nrows}"  # 8+ is too slow to compile
        assert u.shape[1] % (B.shape[1] * nrows) == 0, f"{nrows}, {u.shape}, {B.shape}"
        ctx.delta_softplus = delta_softplus
        ctx.nrows = nrows
        # all in float
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if B.dim() == 3:
            B = B.unsqueeze(dim=1)
            ctx.squeeze_B = True
        if C.dim() == 3:
            C = C.unsqueeze(dim=1)
            ctx.squeeze_C = True


        out, x, *rest = selective_scan_cuda.fwd(u, delta, A, B, C, D, None, delta_bias, delta_softplus)
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(
                u, delta, A, B, C, D, None, delta_bias, dout, x, None, None, ctx.delta_softplus,
                False  # option to recompute out_z, not used here
            )

        dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
        dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC
        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None)



def remove_padding(recon_pad, original_shape):

    H, W = original_shape
    h_pad, w_pad = ceil(H/2), ceil(W/2)  # 填充分界点
    
    if H % 2 == 1:
        recon_pad = torch.cat([
            recon_pad[:, :, :h_pad, :],  # 上半部分
            recon_pad[:, :, h_pad+1:, :] # 跳过第h_pad行
        ], dim=2)
    
    if W % 2 == 1:
        recon_pad = torch.cat([
            recon_pad[:, :, :, :w_pad],  # 左半部分
            recon_pad[:, :, :, w_pad+1:] # 跳过第w_pad列
        ], dim=3)
    
    return recon_pad

def merge_center_cross(recon_pad, original_shape):
    B, C, H_pad, W_pad = recon_pad.shape
    H, W = original_shape
    output = recon_pad
    if H % 2 == 1:
        mid = H // 2
        merged_rows = (output[:, :, mid, :] + output[:, :, mid + 1, :]) * 0.5
        output = torch.cat([
            output[:, :, :mid, :],
            merged_rows.unsqueeze(2),
            output[:, :, mid + 2:, :]
        ], dim=2)
    if W % 2 == 1:
        mid = W // 2
        merged_cols = (output[:, :, :, mid] + output[:, :, :, mid + 1]) * 0.5
        output = torch.cat([
            output[:, :, :, :mid],
            merged_cols.unsqueeze(3),
            output[:, :, :, mid + 2:]
        ], dim=3)
    return output




def center_symmetric_pad(x):
    B, C, H, W = x.shape
    
    if W % 2 == 1:
        mid_col = x[:, :, :, W//2:W//2+1]
        x_pad = torch.cat([x[:, :, :, :W//2+1], mid_col, x[:, :, :, W//2+1:]], dim=-1)
    else:
        x_pad = x
    
    if H % 2 == 1:
        mid_row = x_pad[:, :, H//2:H//2+1, :]
        x_pad = torch.cat([x_pad[:, :, :H//2+1, :], mid_row, x_pad[:, :, H//2+1:, :]], dim=-2)
    
    return x_pad

class AdaptiveQuadrantVMamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(4) * 0.25)

    def forward(self, x):
        B, C, H, W = x.shape
        x_pad = center_symmetric_pad(x)  # 使用中心对称填充
        
        h, w = ceil(H/2), ceil(W/2)
        quads = [
            x_pad[:, :, :h, :w],    # TL
            x_pad[:, :, :h, w:],    # TR 
            x_pad[:, :, h:, :w],    # BL
            x_pad[:, :, h:, w:]     # BR
        ]
        
        scans = []
        for i, blk in enumerate(quads):
            if i == 0: seq = blk.flatten(2)
            elif i == 1: seq = blk.flip(-1).flatten(2)
            elif i == 2: seq = blk.flip(-2).flatten(2)
            else: seq = blk.flip(-1, -2).flatten(2)
            scans.append(seq)
            
        scans = torch.stack(scans, dim=1)
        w = F.softmax(self.weights, dim=0).view(1,4,1,1)
        weighted = (scans * w).sum(dim=1, keepdim=True)
        
        return torch.cat([scans, weighted], dim=1)

class MergeQuadrantVMamba(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x_scanned, original_shape):
        B, N, C, L = x_scanned.shape
        H, W = original_shape
        h, w = ceil(H/2), ceil(W/2)
        H_pad, W_pad = 2*h, 2*w

        patches = []
        for i in range(4):
            patch = x_scanned[:, i]
            patch = patch.view(B, C, h, w)
            if i == 0:
                pad = (0, W_pad-w, 0, H_pad-h)
                img = F.pad(patch, pad)
            elif i == 1:
                pad = (w, 0, 0, H_pad-h)
                img = F.pad(patch.flip(-1), pad)

            elif i == 2:
                pad = (0, W_pad-w, h, 0)
                img = F.pad(patch.flip(-2), pad)
            else:
                pad = (w, 0, h, 0)
                img = F.pad(patch.flip(-1,-2), pad)
            patches.append(img)

        # 提取第5个通道作为注意力权重

        attention_weights = x_scanned[:, 4].mean(dim=1, keepdim=True)  # [64, 1, 9]

        attention_weights = attention_weights.view(B, 1, h, w)  # [B, 1, h, w]
        attention_weights = attention_weights.repeat(1, 1, 2, 2)  # 重复2次
        attention_weights = F.softmax(attention_weights.view(1, -1), dim=-1)
        attention_weights = attention_weights.view(B, 1, h*2, w*2)  # 如果输入是3x3，恢复为原形状  h*2


        weighted_patches = []
        for patch in patches:
            # 扩展注意力权重至 [B, C, H_pad, W_pad]，然后与每个窗口相乘
            weight_expanded = attention_weights.expand_as(patch)  # [B, C, H_pad, W_pad]
            weighted_patch = patch * weight_expanded  # 逐元素相乘
            weighted_patches.append(weighted_patch)

        # 合并所有加权后的窗口
        recon = weighted_patches[0] + weighted_patches[1] + weighted_patches[2] + weighted_patches[3]
        # 裁剪回原始尺寸
        recon=merge_center_cross(recon,(H,W))
        return recon#[:, :, :H, :W]





def quadrant_vmamba_tensor(x, scanner):
    return scanner(x)

def merge_quadrant_vmamba(x_scanned, original_shape, merger):
    return merger(x_scanned, original_shape)


def cross_selective_scan_cross(
        x1: torch.Tensor = None,
        x2: torch.Tensor = None,
        x_proj_weight: torch.Tensor = None,
        x_proj_weight1: torch.Tensor = None,
        x_proj_bias: torch.Tensor = None,
        dt_projs_weight: torch.Tensor = None,
        dt_projs_weight1: torch.Tensor = None,

        dt_projs_bias: torch.Tensor = None,
        dt_projs_bias1: torch.Tensor = None,

        A_logs: torch.Tensor = None,
        A_logs1: torch.Tensor = None,

        Ds: torch.Tensor = None,
        Ds1: torch.Tensor = None,

        out_norm: torch.nn.Module = None,
        nrows=-1,
        delta_softplus=True,
        to_dtype=True,
        step_size=2,
):
    B, D, H, W = x1.shape
    D, N = A_logs.shape
    K, D, R = dt_projs_weight.shape
    L = H * W
    if nrows < 1:
        if D % 4 == 0:
            nrows = 4
        elif D % 3 == 0:
            nrows = 3
        elif D % 2 == 0:
            nrows = 2
        else:
            nrows = 1
    # H * W
    ori_h, ori_w = H, W

    x =x1*x2 +x1  #64 256 6 6  b c h w
    x2 =x1*x2+x2


    scanner = AdaptiveQuadrantVMamba().to(x.device)
    merger  = MergeQuadrantVMamba().to(x.device)
    

    xs =quadrant_vmamba_tensor(x, scanner)  
    xs2 =quadrant_vmamba_tensor(x2, scanner)  
    xs=xs+xs2[:, [0, 2, 1, 3,4], :, :]


    H = math.ceil(H / step_size)
    W = math.ceil(W / step_size)  #3 3
    L = H * W
    x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, x_proj_weight)
    if x_proj_bias is not None:
        x_dbl = x_dbl + x_proj_bias.view(1, K, -1, 1)
    dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
    dts = torch.einsum("b k r l, k d r -> b k d l", dts, dt_projs_weight)

    xs = xs.view(B, -1, L).to(torch.float)

    dts = dts.contiguous().view(B, -1, L).to(torch.float)
    As = -torch.exp(A_logs.to(torch.float))
    Bs = Bs.contiguous().to(torch.float)
    Cs = Cs.contiguous().to(torch.float)
    Ds = Ds.to(torch.float)  # (K * c)
    delta_bias = dt_projs_bias.view(-1).to(torch.float)

    def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, nrows=1):    #S6模块
        return SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows)

    ys: torch.Tensor = selective_scan(
        xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus, nrows,
    ).view(B, K, -1, L)

    ori_h, ori_w = int(ori_h), int(ori_w)

    y =merge_quadrant_vmamba(ys, (ori_h,ori_w), merger)#5

    y = y.reshape(B, D, -1)

    H = ori_h
    W = ori_w
    y = y.transpose(dim0=1, dim1=2).contiguous()

    y = out_norm(y).view(B, H, W, -1)  #64 4 4 256


    return (y.to(x.dtype) if to_dtype else y)









class Cross_layer(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0
    ):
        super().__init__()
        self.d_model = hidden_dim

    def forward(self, Fuse, x1,x2):

        F_1 =  x1 +Fuse
        F_2 =  x2 +Fuse

        return F_1, F_2

class SS2D_cross_new(nn.Module):
    def __init__(
            self,
            # basic dims ===========
            d_model=128,
            d_state=16,
            ssm_ratio=2.0,
            ssm_rank_ratio=2.0,
            dt_rank="auto",
            act_layer=nn.SiLU,
            # dwconv ===============
            d_conv=3,  # < 2 means no conv
            conv_bias=True,
            # ======================
            dropout=0.0,
            bias=False,
            # dt init ==============
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            simple_init=False,
            # ======================
            forward_type="v2",
            # ======================
            step_size=2,
            **kwargs,
    ):
        """
        ssm_rank_ratio would be used in the future...
        """
        factory_kwargs = {"device": None, "dtype": None}
        super().__init__()
        d_expand = int(ssm_ratio * d_model)
        d_inner = int(min(ssm_rank_ratio, ssm_ratio) * d_model) if ssm_rank_ratio > 0 else d_expand
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.d_state = math.ceil(d_model / 6) if d_state == "auto" else d_state  # 20240109
        self.d_conv = d_conv

        self.step_size = step_size

        # disable z act ======================================
        self.disable_z_act = forward_type[-len("nozact"):] == "nozact"
        if self.disable_z_act:
            forward_type = forward_type[:-len("nozact")]

        # softmax | sigmoid | norm ===========================
        if forward_type[-len("softmax"):] == "softmax":
            forward_type = forward_type[:-len("softmax")]
            self.out_norm = nn.Softmax(dim=1)
        elif forward_type[-len("sigmoid"):] == "sigmoid":
            forward_type = forward_type[:-len("sigmoid")]
            self.out_norm = nn.Sigmoid()
        else:
            self.out_norm = nn.LayerNorm(d_inner)

        # forward_type =======================================
        self.forward_core = dict(
            v0=self.forward_corev0,
            v2=self.forward_corev2,
        ).get(forward_type, self.forward_corev2)
        self.K = 4 if forward_type not in ["share_ssm"] else 1
        self.K1 = 5 if forward_type not in ["share_ssm"] else 1
 
        self.K2 = self.K if forward_type not in ["share_a"] else 1

        # in proj =======================================
        self.in_proj1 = nn.Linear(d_model, d_expand * 2, bias=bias, **factory_kwargs)
        self.in_proj2 = nn.Linear(d_model, d_expand * 2, bias=bias, **factory_kwargs)
        self.act1: nn.Module = act_layer()
        self.act2: nn.Module = act_layer()

############

        # conv =======================================
        if self.d_conv > 1:
            self.conv2d = nn.Conv2d(
                in_channels=d_expand,
                out_channels=d_expand,
                groups=d_expand,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )

        # rank ratio =====================================
        self.ssm_low_rank = False
        if d_inner < d_expand:
            self.ssm_low_rank = True
            self.in_rank = nn.Conv2d(d_expand, d_inner, kernel_size=1, bias=False, **factory_kwargs)
            self.out_rank = nn.Linear(d_inner, d_expand, bias=False, **factory_kwargs)

        # x proj ============================
        self.x_proj = [
            nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj1 = [
            nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K1)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj1], dim=0))  # (K, N, inner)
        self.x_proj_weight1 = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K, N, inner)

        del self.x_proj
        del self.x_proj1

       # print(self.x_proj_weight.shape)  # 输出张量的维度

        # dt proj ============================
        self.dt_projs = [
            self.dt_init(self.dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.dt_projs1 = [
            self.dt_init(self.dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K1)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs1], dim=0))  # (K, inner, rank)
        self.dt_projs_weight1 = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs1], dim=0))  # (K, inner)
        self.dt_projs_bias1 = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K, inner)

        del self.dt_projs
        del self.dt_projs1

        # A, D =======================================
        self.A_logs = self.A_log_init(self.d_state, d_inner, copies=self.K1, merge=True)  # (K * D, N)
        self.A_logs1 = self.A_log_init(self.d_state, d_inner, copies=self.K2, merge=True)  # (K * D, N)

        self.Ds = self.D_init(d_inner, copies=self.K1, merge=True)  # (K * D)
        self.Ds1 = self.D_init(d_inner, copies=self.K2, merge=True)  # (K * D)


        # out proj =======================================
        self.out_proj = nn.Linear(d_expand, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        if simple_init:
            # simple init dt_projs, A_logs, Ds
            self.Ds = nn.Parameter(torch.ones((self.K2 * d_inner)))
            self.A_logs = nn.Parameter(
                torch.randn((self.K2 * d_inner, self.d_state)))  # A == -A_logs.exp() < 0; # 0 < exp(A * dt) < 1
            self.dt_projs_weight = nn.Parameter(torch.randn((self.K, d_inner, self.dt_rank)))
            self.dt_projs_bias = nn.Parameter(torch.randn((self.K, d_inner)))

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    # only used to run previous version
    def forward_corev0(self, x: torch.Tensor, to_dtype=False, channel_first=False):   #ssm
        # def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, nrows=1):
        #     return SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows)

        self.selective_scan = selective_scan_fn

        if not channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)
        print("xs",xs.shape)  #64 4 5 1280
        print(self.x_proj_weight1.shape)  # 输出张量的维度
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight1)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank1, self.d_state1, self.d_state1], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight1)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs1.float()  # (b, k, d_state, l)
        Cs = Cs1.float()  # (b, k, d_state, l)

        As = -torch.exp(self.A_logs1.float())  # (k * d, d_state)
        Ds = self.Ds1.float()  # (k * d)
        dt_projs_bias = self.dt_projs_bias1.float().view(-1)  # (k * d)

        # assert len(xs.shape) == 3 and len(dts.shape) == 3 and len(Bs.shape) == 4 and len(Cs.shape) == 4
        # assert len(As.shape) == 2 and len(Ds.shape) == 1 and len(dt_projs_bias.shape) == 1

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        # assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = y.transpose(dim0=1, dim1=2).contiguous()  # (B, L, C)
        y = self.out_norm(y).view(B, H, W, -1)

        return (y.to(x.dtype) if to_dtype else y)

    def forward_corev2(self, x1: torch.Tensor, x2: torch.Tensor, nrows=-1, channel_first=False, step_size=2):
        nrows = 1

       # print("x1",x1.shape)  #64 256 6 6 
        if not channel_first:
            x1 = x1.permute(0, 3, 1, 2).contiguous()
            x2 = x2.permute(0, 3, 1, 2).contiguous()
        if self.ssm_low_rank:
            x1 = self.in_rank(x1)
            x2 = self.in_rank(x2)

        x= cross_selective_scan_cross(
            x1, x2, self.x_proj_weight,self.x_proj_weight1, None, self.dt_projs_weight,self.dt_projs_weight1, self.dt_projs_bias,self.dt_projs_bias1,
            self.A_logs,self.A_logs1, self.Ds, self.Ds1,getattr(self, "out_norm", None),
            nrows=nrows, delta_softplus=True, step_size=step_size
        )

     #   print("x",x.shape)  #64 6 6 256
        if self.ssm_low_rank:
            x = self.out_rank(x)

        
        return x

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, **kwargs):
        #print("x1",x1.shape) 64 6 6 128

        xz1 = self.in_proj1(x1)
        xz2 = self.in_proj2(x2)
        if self.d_conv > 1:
            x11, z1 = xz1.chunk(2, dim=-1)  # (b, h, w, d)
            x22, z2 = xz2.chunk(2, dim=-1)  # (b, h, w, d)
            #print("x1",x1.shape)  #64 256 6 6
           # print(self.disable_z_act)
            if not self.disable_z_act:
                z1 = self.act1(z1)
                z2 = self.act2(z1)
            x11 = x11.permute(0, 3, 1, 2).contiguous()
            x22 = x22.permute(0, 3, 1, 2).contiguous()
            x11 = self.act1(self.conv2d(x11))  # (b, d, h, w)
            x22 = self.act2(self.conv2d(x22))
      #  print("x1",x11.shape)  #64 256 6 6
        y = self.forward_core(x11, x22, channel_first=(self.d_conv > 1), step_size=self.step_size)

        y1 = y +z1
        y2 = y1 +z2
        y = y1+y2

        out = self.dropout(self.out_proj(y))    #y0用来跑对比试验 在这里换就行
        return out

class eca_layer(nn.Module):
    """Constructs a ECA module.

    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """

    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)
        y_ = y.squeeze(-1).transpose(-1, -2)

        # Two different branches of ECA module
        y = self.conv(y_)
        y = y.transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)

class mamba_new(nn.Module):  
        
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.ln_2 = norm_layer(hidden_dim)
        # self.Cross_layer = Cross_layer(hidden_dim)
        self.fas_mamba = SS2D_cross_new(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.eca = eca_layer(channel=hidden_dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, input1: torch.Tensor):
        x_1 = input1.permute(0, 3, 1, 2)  # b c h w
        x_2 = input1.permute(0, 3, 2, 1)  # b c w h

        x_fuse = torch.add(x_1, x_2, alpha=1)
        f1, f2 = x_1 + x_fuse, x_2 + x_fuse

        f1 = f1.permute(0, 2, 3, 1)
        f2 = f2.permute(0, 2, 3, 1)

        x_ssm = self.fas_mamba(self.ln_1(f1), self.ln_2(f2))  # (b, h, w, c)

        x_perm = x_ssm.permute(0, 3, 1, 2)  # (b, c, h, w)
        x_spatial = self.eca(x_perm)          # (b, c, h, w)
        x_spatial = x_spatial.permute(0, 2, 3, 1)

        return input1 + x_ssm + x_spatial



if __name__ == "__main__":
    net = mamba_new(hidden_dim=2).to(device="cuda:0")  # 输入需要是64 50 64
    x1 = torch.rand((64, 4, 4,2)).to(device="cuda:0")  #b h w c
    a = net(x1)
    print(a.shape)  # Output shape: 64 6 6 128
