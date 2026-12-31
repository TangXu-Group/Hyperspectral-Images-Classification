import torch
from torch import nn
from torch.nn import functional as F
import numbers
from einops import rearrange
from einops.layers.torch import Reduce
from models.mamba_new import mamba_new
from models.GGP import GGPM
from models.GEM import SSI



class PatchEmbed(nn.Module):

    def __init__(self, img_size=128, patch_size=4, in_chans=3, embed_dim=128, norm_layer=None):
        super().__init__()

        self.proj2 = nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=1,padding=0,)
        self.proj3 = nn.Conv2d(in_chans, embed_dim, kernel_size=2, stride=1,padding=0,)
        self.proj4 = nn.Conv2d(in_chans, embed_dim, kernel_size=2, stride=1,padding=0)

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None
        self.pos_drop = nn.Dropout(p=0.)

    def forward(self, x):
        x = self.proj2(x)
        x = self.proj3(x)
        x = self.proj4(x)
        x = x.permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2)
        x = self.pos_drop(x)
        return x


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class FFN(nn.Module):
    def __init__(self, dim, bias,kernel_size):
        super(FFN, self).__init__()
        if kernel_size not in [3, 5, 7]:
            raise ValueError("Invalid kernel_size. Must be 3, 5, or 7.")

        self.kernel_size = kernel_size
        hidden_features = 160    #180

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,groups=hidden_features, bias=bias) #dwconv
        self.dwconv5x5 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2,
                                   groups=hidden_features, bias=bias)
        self.dwconv7x7 = nn.Conv2d(hidden_features, hidden_features, kernel_size=7, stride=1, padding=3,
                                   groups=hidden_features, bias=bias)
        self.relu3 = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.project_out1 = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1 = self.relu3(self.dwconv3x3(x))
        x2 = self.relu3(self.dwconv5x5(x))
        x3 = self.relu3(self.dwconv7x7(x))

        x1 = self.project_out(x1)
        x2 = self.project_out(x2)
        x3 = self.project_out(x3)
        x = x1+x2+x3
        return x


class Mamba_FEM(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, kernel_size, k, group_num):
        super(Mamba_FEM, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.mamba1=mamba_new(hidden_dim=dim)

        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn_conv = FFN(dim, bias, kernel_size=5)

    def forward(self, x):
        x = self.norm1(x)
        x = x.permute(0, 2, 3, 1)  # Change channel order from (64, 128, 6, 6) to (64, 6, 6, 128)
        x = x + self.mamba1(x)  # selective_Attention_topk
        x = x.permute(0, 3, 1, 2)  # Change channel order back to (64, 128, 6, 6)
        x = x + self.ffn_conv(self.norm2(x))

        return x



def cc(img1, img2):
    N, C= img1.shape
    KLloss = torch.nn.KLDivLoss(reduction="batchmean")
    img1 = img1.reshape(N, -1)
    img2 = img2.reshape(N, -1)
    img1 = F.log_softmax(img1, dim=1)
    img2 = F.softmax(img2, dim=1)
    return KLloss(img1,img2)

class _SGFAMamba(nn.Module):
    def __init__(self,
                 embed_dim=64,
                 img_size=128,
                 patch_size=4,
                 norm_layer=nn.LayerNorm,
                 num_heads=8,
                 drop_rate=0.,
                 num_classes=9,
                 kernel_size=3,
                 group_num=4,
                 k=48,
                 data_patch_size=9
                 ):
        super(_SGFAMamba, self).__init__()
        self.num_features = embed_dim
        self.conv0 = nn.Conv2d(k, embed_dim, 3, 1, 1)  #p102 48h   176
        self.conv1 = nn.Conv2d(128, 64, 5, 1, 1)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer)
        self.Mamba_FEM=Mamba_FEM(
            dim=embed_dim, num_heads=num_heads, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',
            kernel_size=kernel_size, k=k, group_num=group_num
        )


        self.mlp_head = nn.Sequential(
            Reduce('b d h w -> b d', 'mean'),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )
        self.mlp_head1 = nn.Sequential(
            Reduce('b d h w -> b d', 'mean'),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64)
        )

        mlp1_in = 64 * (data_patch_size - 2) ** 2
        self.MLP1 = nn.Linear(mlp1_in, 64)    #5e4   1e4 3136
        self.to_cls_token = nn.Identity()
        self.MLP2 =nn.Linear(768, 64)
        self.GGP = GGPM(128, 64, 0.)
        self.SSI =SSI(in_chn=128)  # 消融实验：移除SSI模块

    def forward(self, x, y_text, x_proto,labels=None):
        b,c,h,w = x.size()

        x = torch.squeeze(x)
        # 每类文本与同类视觉原型融合：[K, 64]
        y_text = self.MLP2(y_text) + x_proto

        if labels is not None:
            y_text = y_text[labels.long()]
        else:
            y_text = y_text.max(dim=0, keepdim=True).values.expand(b, -1)
            #y_text = y_text.mean(dim=0, keepdim=True).expand(b, -1)

        S_tv = self.to_cls_token(y_text)  #语义特征加视觉原型空间
        x_v = self.conv0(x)  



        x_gg =self.GGP(x_v)      #GGP
        x_gg =self.conv1(x_gg)
        x_gg =x_gg.reshape(b,-1)
        S_gg =self.MLP1(x_gg)  #全局泛化特征



        gen_loss =cc(S_tv,S_gg)  # 消融实验：移除gen_loss


        x_vl = self.patch_embed(x_v)  #GEM
        x_vl = self.SSI(x_vl)       #gem

        S_vl = self.mlp_head1(x_vl)  #局部泛化特征
        x_fem = self.Mamba_FEM(x_vl)
        x_cls = self.mlp_head(x_fem)
        gen_loss =cc(S_tv,S_vl)+gen_loss  # 消融实验：移除gen_loss

        return x_cls,gen_loss,S_gg


def SGFAMamba(ps, k, group_num, emb_dim, num_classes, data_patch_size=9):
    model = _SGFAMamba(
        embed_dim=emb_dim,
        img_size=256,
        patch_size=ps,
        norm_layer=nn.LayerNorm,
        num_heads=8,
        drop_rate=0.,
        num_classes=num_classes,
        group_num=group_num,
        k=k,
        data_patch_size=data_patch_size,
    )
    return model


if __name__ == '__main__':
    input = torch.rand(64,48,9,9).cuda()
    input2 = torch.rand(7,768).cuda()
    x_proto = torch.rand((7, 64)).cuda()

    model = SGFAMamba(ps=2, k=48, group_num=4, emb_dim=128, num_classes=7).cuda()
    output,_,_= model(input,input2,x_proto)
    print(output.size())

