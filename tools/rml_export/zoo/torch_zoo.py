"""The zoo models as torch.nn.Modules, loaded from zoo/weights.py."""

import torch
import torch.nn.functional as F
from torch import nn

from weights import CONFIGS, weights


def _linear(w, b):
    layer = nn.Linear(w.shape[0], w.shape[1])
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(w.T.copy()))
        layer.bias.copy_(torch.from_numpy(b))
    return layer


def _layer_norm(g, b):
    layer = nn.LayerNorm(g.shape[0], eps=1e-5)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(g))
        layer.bias.copy_(torch.from_numpy(b))
    return layer


class Mlp(nn.Module):
    def __init__(self, cfg, w):
        super().__init__()
        n = len(cfg["sizes"]) - 1
        self.layers = nn.ModuleList(_linear(w[f"fc{i}.w"], w[f"fc{i}.b"]) for i in range(n))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers):
                x = F.relu(x)
        return x


class Cnn(nn.Module):
    def __init__(self, cfg, w):
        super().__init__()
        chans = cfg["channels"]
        self.convs = nn.ModuleList()
        for i in range(len(chans) - 1):
            conv = nn.Conv2d(chans[i], chans[i + 1], 3, padding=1)
            with torch.no_grad():
                conv.weight.copy_(torch.from_numpy(w[f"conv{i}.w"]))
                conv.bias.copy_(torch.from_numpy(w[f"conv{i}.b"]))
            self.convs.append(conv)
        self.fc = _linear(w["fc.w"], w["fc.b"])

    def forward(self, x):
        for conv in self.convs:
            x = F.max_pool2d(F.relu(conv(x)), 2)
        return F.log_softmax(self.fc(torch.flatten(x, 1)), dim=-1)


class TransformerBlock(nn.Module):
    """Pre-norm GPT block: causal multi-head attention and a tanh-GELU MLP."""

    def __init__(self, cfg, w):
        super().__init__()
        self.heads = cfg["heads"]
        self.ln1 = _layer_norm(w["ln1.g"], w["ln1.b"])
        self.ln2 = _layer_norm(w["ln2.g"], w["ln2.b"])
        self.qkv = _linear(w["qkv.w"], w["qkv.b"])
        self.proj = _linear(w["proj.w"], w["proj.b"])
        self.fc1 = _linear(w["fc1.w"], w["fc1.b"])
        self.fc2 = _linear(w["fc2.w"], w["fc2.b"])

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        heads = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class LayerNormGelu(nn.Module):
    def __init__(self, cfg, w):
        super().__init__()
        self.ln = _layer_norm(w["ln.g"], w["ln.b"])
        self.fc = _linear(w["fc.w"], w["fc.b"])

    def forward(self, x):
        return F.gelu(self.fc(self.ln(x)), approximate="tanh")


_CLASSES = {"mlp": Mlp, "cnn": Cnn, "transformer_block": TransformerBlock, "layernorm_gelu": LayerNormGelu}


def build(model, size):
    return _CLASSES[model](CONFIGS[model][size], weights(model, size)).eval()
