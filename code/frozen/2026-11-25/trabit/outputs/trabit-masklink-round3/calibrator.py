"""Predict center intensity and residual scale from five partially reconstructed planes."""
import torch
from torch import nn
from torch.nn import functional as F

class Calibrator(nn.Module):
    def __init__(self,channels=48,blocks=5):
        super().__init__()
        self.stem=nn.Conv2d(13,channels,3,padding=1)
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv2d(channels,channels,3,padding=1),nn.LeakyReLU(.1),
                                                nn.Conv2d(channels,channels,3,padding=1)) for _ in range(blocks))
        self.head=nn.Conv2d(channels,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,planes,level,stage):
        valid=(planes!=0).float()
        centered=(planes.float()-900.)*valid/512.
        den=F.avg_pool2d(valid.sum(1,keepdim=True),3,stride=1,padding=1)
        smoothed=F.avg_pool2d(centered.sum(1,keepdim=True),3,stride=1,padding=1)/den.clamp_min(.01)
        spatial=torch.ones_like(smoothed)
        inputs=torch.cat((centered,valid,smoothed,spatial*(level/3.),spatial*stage),dim=1)
        h=F.leaky_relu(self.stem(inputs),.1)
        for block in self.blocks:
            h=F.leaky_relu(h+.3*block(h),.1)
        out=self.head(h).float()
        return 900.+512.*smoothed[:,0]+256.*out[:,0],out[:,1].clamp(-3,3)

