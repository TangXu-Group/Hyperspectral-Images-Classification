import torch
import torch.nn as nn
from torch.nn import init
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics.pairwise import cosine_similarity
import logging
import math
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_self_loops, get_laplacian
import torch.nn.functional as F
from mamba_ssm import Mamba
import sys
import os
from models.mamba_new import SS2D_cross_new


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class GGPM(nn.Module):
    def __init__(self, input_dim, hid_dim, p_dropout):
        super(GGPM, self).__init__()
        self.ln = nn.LayerNorm(input_dim)
        self.ln1 = nn.LayerNorm(input_dim)
        self.mlp = Mlp(input_dim,2*input_dim, input_dim)
        self.ma = SS2D_cross_new(d_model=input_dim, dropout=0., d_state=4)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.ln(x)
        x1 = x.permute(0, 2, 1, 3)  # 空间 H/W 互换，保持 [B, H, W, C]
        x = self.ma(x, x1)
        x = x.reshape(x.size(0), -1, x.size(3))  # [B, H*W, C]

        x = self.ln1(x)
        out = self.mlp(self.ln(x))
        out = out.reshape(out.size(0), h, w, -1)  # [B, H, W, C]
        out = out.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        return out


if __name__ == "__main__":
    batch_size = 64
    num_nodes = 81
    input_dim = 128
    hid_dim = 64
    p_dropout = 0.

    x = torch.rand(64, 128, 5,5).to('cuda')

    model = GGPM(input_dim, hid_dim, p_dropout).to('cuda')

    output = model(x)

    print("Output shape:", output.shape)