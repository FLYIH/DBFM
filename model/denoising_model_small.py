import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary
from math import log as ln
from .parts import *

class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        noise_level=noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding
  
class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super().__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels * 2 if self.use_affine_level else out_channels),
            nn.SiLU(),
            nn.Linear(
                out_channels * 2 if self.use_affine_level else out_channels,
                out_channels * (2 if self.use_affine_level else 1)
            )
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(
                batch, -1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1)
        return x
  
class HNFBlock(nn.Module):
    def __init__(self, input_size, hidden_size, dilation):
        super().__init__()
        
        self.filters = nn.ModuleList([
            Conv1d(input_size, hidden_size//4, 3, dilation=dilation, padding=1*dilation, padding_mode='reflect'),
            Conv1d(hidden_size, hidden_size//4, 5, dilation=dilation, padding=2*dilation, padding_mode='reflect'),
            Conv1d(hidden_size, hidden_size//4, 9, dilation=dilation, padding=4*dilation, padding_mode='reflect'),
            Conv1d(hidden_size, hidden_size//4, 15, dilation=dilation, padding=7*dilation, padding_mode='reflect'),
        ])
        
        self.conv_1 = Conv1d(hidden_size, hidden_size, 9, padding=4, padding_mode='reflect')
        
        self.norm = nn.InstanceNorm1d(hidden_size//2)
        
        self.conv_2 = Conv1d(hidden_size, hidden_size, 9, padding=4, padding_mode='reflect')
        
    def forward(self, x):
        residual = x
        
        filts = []
        for layer in self.filters:
            filts.append(layer(x))
            
        filts = torch.cat(filts, dim=1)
        
        nfilts, filts = self.conv_1(filts).chunk(2, dim=1)
        
        filts = F.leaky_relu(torch.cat([self.norm(nfilts), filts], dim=1), 0.2)
        
        filts = F.leaky_relu(self.conv_2(filts), 0.2)
        
        return filts + residual

class Mamba1DBlock(nn.Module):
    def __init__(
        self, d_model, depth=2, n_layer_each=1, bidirectional='True',
        kernel_size=15, padding=7, use_bn=True
    ):
        super().__init__()
        self.bidirectional = bool(bidirectional)

        merge_in = d_model * 2 if self.bidirectional else d_model
        Norm = nn.BatchNorm1d if use_bn else (lambda c: nn.InstanceNorm1d(c, affine=True))

        self.cores = nn.ModuleList([
            MambaBlock(in_channels=d_model, n_layer=n_layer_each, bidirectional=self.bidirectional)
            for _ in range(depth)
        ])

        self.merges = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(merge_in, d_model, kernel_size=kernel_size, padding=padding),
                Norm(d_model),
                SELayer(d_model)
            )
            for _ in range(depth)
        ])

    def forward(self, x):  # x: [B, C, L]
        residual = x
        for core, merge in zip(self.cores, self.merges):
            h = core(x.permute(0, 2, 1))   # [B,L,2C]
            h = h.permute(0, 2, 1)         # [B,2C,L]
            x = merge(h)            
        return x + residual

class Bridge(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.encoding = FeatureWiseAffine(input_size, hidden_size, use_affine_level=1)
        self.input_conv = Conv1d(input_size, input_size, 3, padding=1, padding_mode='reflect')
        self.output_conv = Conv1d(input_size, hidden_size, 3, padding=1, padding_mode='reflect')
    
    def forward(self, x, noise_embed):
        x = self.input_conv(x)
        x = self.encoding(x, noise_embed)
        return self.output_conv(x)
    

class ConditionalModel(nn.Module):
    def __init__(self, feats=80, in_channels=12):
        super(ConditionalModel, self).__init__()
        self.stream_x = nn.ModuleList([
            nn.Sequential(Conv1d(in_channels, feats, 9, padding=4, padding_mode='reflect'),
                          nn.LeakyReLU(0.2)),
            HNFBlock(feats, feats, 1),
            Mamba1DBlock(feats),
            HNFBlock(feats, feats, 2),
            Mamba1DBlock(feats),
            Mamba1DBlock(feats),
        ])
        
        self.stream_cond = nn.ModuleList([
            nn.Sequential(Conv1d(in_channels, feats, 9, padding=4, padding_mode='reflect'),
                          nn.LeakyReLU(0.2)),
            HNFBlock(feats, feats, 1),
            Mamba1DBlock(feats),
            HNFBlock(feats, feats, 2),
            Mamba1DBlock(feats),
            Mamba1DBlock(feats),
        ])
        
        self.embed = PositionalEncoding(feats)
        
        self.bridge = nn.ModuleList([
            Bridge(feats, feats),
            Bridge(feats, feats),
            Bridge(feats, feats),
            Bridge(feats, feats),
            Bridge(feats, feats),
        ])
        
        self.conv_out = Conv1d(feats, 12, 9, padding=4, padding_mode='reflect')
        
    def forward(self, x, cond, noise_scale):
        noise_embed = self.embed(noise_scale)
        xs = []
        for layer, br in zip(self.stream_x, self.bridge):
            x = layer(x)
            xs.append(br(x, noise_embed)) 
        
        for x, layer in zip(xs, self.stream_cond):
            cond = layer(cond)+x
        
        return self.conv_out(cond)

if __name__ == "__main__":    
    net = ConditionalModel(80).cuda()
    #leaf = frontend.Leaf(sample_rate=400, n_filters=128, window_len=65, window_stride=40).cuda()
    x = torch.randn(10,12,5000).cuda()
    y = torch.randn(10,1).cuda()
    z = net(x,x,y)
    
    # print(z.shape)
    
    summary(net)
    
    
    