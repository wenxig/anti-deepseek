"""Small text encoders using the sequence-v3 character and padding contract."""
import torch
from torch import nn


class RepConv17(nn.Module):
    """Sum four linear depthwise branches before convolution, including during training."""

    def __init__(self, width):
        super().__init__()
        scales = ((3, 1), (5, 1), (5, 2), (5, 4))
        self.branches = nn.ModuleList(
            nn.Conv1d(width, width, k, groups=width, dilation=d, padding=d * (k // 2))
            for k, d in scales
        )
        offsets = [8 + d * (i - k // 2) for k, d in scales for i in range(k)]
        self.register_buffer('placement', torch.eye(17)[offsets])

    def fused(self):
        weight = torch.cat([b.weight for b in self.branches], dim=2) @ self.placement
        bias = torch.stack([b.bias for b in self.branches]).sum(0)
        return weight, bias

    def forward(self, x):
        weight, bias = self.fused()
        return nn.functional.conv1d(x, weight, bias, padding=8, groups=self.branches[0].groups)


class MultiScaleCNN(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.local = nn.Sequential(nn.Dropout(0.15), nn.Conv1d(32, 48, 3, padding=1), nn.ReLU())
        self.context = nn.Sequential(RepConv17(48), nn.Conv1d(48, 48, 1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(192, 48), nn.ReLU(), nn.Dropout(0.25), nn.Linear(48, 1))

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(1).float()
        local = self.local(self.embedding(ids).transpose(1, 2)) * mask
        context = self.context(local) * mask
        both = torch.cat((local, context), dim=1)
        pooled = torch.cat((both.amax(2), both.sum(2) / mask.sum(2)), dim=1)
        return self.head(pooled).squeeze(1)


class RichAttention(nn.Module):
    """Local word order, single-head self-attention and four masked sentence summaries."""

    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.local = nn.Sequential(nn.Dropout(0.15), nn.Conv1d(32, 48, 5, padding=2), nn.ReLU())
        self.qkv = nn.Linear(48, 3 * 32)
        self.mix = nn.Linear(32, 48)
        self.norm = nn.LayerNorm(48)
        self.pool = nn.Linear(48, 1)
        self.head = nn.Sequential(nn.Linear(192, 48), nn.ReLU(), nn.Dropout(0.25), nn.Linear(48, 1))

    def forward(self, ids):
        pad = (ids == 0).unsqueeze(2)
        x = self.local(self.embedding(ids).transpose(1, 2)).transpose(1, 2)
        q, k, v = self.qkv(x).chunk(3, dim=2)
        logits = q @ k.transpose(1, 2) / (32 ** 0.5)
        attn = logits.masked_fill(pad.transpose(1, 2), -1e4).softmax(2)
        x = self.norm(x + self.mix(attn @ v))
        alpha = self.pool(x).masked_fill(pad, -1e4).softmax(1)
        mean = x.masked_fill(pad, 0).sum(1) / (~pad).float().sum(1)
        maximum = x.masked_fill(pad, -1e4).amax(1)
        pooled = torch.cat((x[:, 0], mean, maximum, (alpha * x).sum(1)), dim=1)
        return self.head(pooled).squeeze(1)
