"""The zoo models as torch.nn.Modules, loaded from zoo/weights.py."""

import torch
import torch.nn.functional as F
from torch import nn

from weights import CONFIGS, time_frequencies, weights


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
    """Pre-norm block: multi-head attention (causal or not) and a tanh-GELU MLP."""

    def __init__(self, cfg, w, prefix="", causal=True):
        super().__init__()
        self.heads = cfg["heads"]
        self.causal = causal
        self.ln1 = _layer_norm(w[prefix + "ln1.g"], w[prefix + "ln1.b"])
        self.ln2 = _layer_norm(w[prefix + "ln2.g"], w[prefix + "ln2.b"])
        self.qkv = _linear(w[prefix + "qkv.w"], w[prefix + "qkv.b"])
        self.proj = _linear(w[prefix + "proj.w"], w[prefix + "proj.b"])
        self.fc1 = _linear(w[prefix + "fc1.w"], w[prefix + "fc1.b"])
        self.fc2 = _linear(w[prefix + "fc2.w"], w[prefix + "fc2.b"])

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        heads = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=self.causal)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class LayerNormGelu(nn.Module):
    def __init__(self, cfg, w):
        super().__init__()
        self.ln = _layer_norm(w["ln.g"], w["ln.b"])
        self.fc = _linear(w["fc.w"], w["fc.b"])

    def forward(self, x):
        return F.gelu(self.fc(self.ln(x)), approximate="tanh")


def _param(a):
    return nn.Parameter(torch.from_numpy(a.copy()))


class _Stack(nn.Module):
    """Blocks, a final layer norm and a linear head, shared by the three transformers."""

    def __init__(self, cfg, w, causal):
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg, w, f"blocks.{i}.", causal) for i in range(cfg["layers"])
        )
        self.ln_f = _layer_norm(w["ln_f.g"], w["ln_f.b"])
        self.head = _linear(w["head.w"], w["head.b"])

    def trunk(self, x):
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)


class Vit(_Stack):
    def __init__(self, cfg, w):
        super().__init__(cfg, w, causal=False)
        self.patch = cfg["patch"]
        self.embed = _linear(w["patch.w"], w["patch.b"])
        self.cls = _param(w["cls"])
        self.pos = _param(w["pos"])

    def forward(self, x):
        b, c, h, wd = x.shape
        p = self.patch
        patches = x.reshape(b, c, h // p, p, wd // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)
        x = torch.cat([self.cls.expand(b, -1, -1), self.embed(patches)], dim=1) + self.pos
        return self.head(self.trunk(x)[:, 0])


class TokenTransformer(_Stack):
    """Token and position embeddings into the stack; encoder (bidirectional) or GPT (causal)."""

    def __init__(self, cfg, w, causal):
        super().__init__(cfg, w, causal)
        self.tok = nn.Embedding.from_pretrained(torch.from_numpy(w["tok"]), freeze=True)
        self.pos = _param(w["pos"])

    def forward(self, tokens):
        return self.head(self.trunk(self.tok(tokens) + self.pos))


class Recurrent(nn.Module):
    """nn.RNN (tanh) or nn.LSTM over [B, T, I], with a linear head on the last hidden state."""

    def __init__(self, cfg, w, lstm):
        super().__init__()
        kind = nn.LSTM if lstm else nn.RNN
        self.rnn = kind(cfg["input"], cfg["hidden"], batch_first=True)
        with torch.no_grad():
            self.rnn.weight_ih_l0.copy_(torch.from_numpy(w["w_ih"].T.copy()))
            self.rnn.weight_hh_l0.copy_(torch.from_numpy(w["w_hh"].T.copy()))
            self.rnn.bias_ih_l0.copy_(torch.from_numpy(w["b_ih"]))
            self.rnn.bias_hh_l0.copy_(torch.from_numpy(w["b_hh"]))
        self.head = _linear(w["head.w"], w["head.b"])

    def forward(self, x):
        y, _ = self.rnn(x)
        return self.head(y[:, -1])


class Ssm(nn.Module):
    """Diagonal linear state-space layer: h_t = a h_{t-1} + x_t W_in, y_t = h_t W_out + b."""

    def __init__(self, cfg, w):
        super().__init__()
        self.a = _param(w["a"])
        self.w_in = _param(w["w_in"])
        self.out = _linear(w["w_out"], w["b_out"])

    def forward(self, x):
        u = x @ self.w_in
        h = torch.zeros_like(u[:, 0])
        ys = []
        for t in range(u.shape[1]):
            h = self.a * h + u[:, t]
            ys.append(h)
        return self.out(torch.stack(ys, dim=1))


class Generative(nn.Module):
    """The autoencoder, VAE (noise as a second input) and GAN generator: MLP encoder and decoder."""

    def __init__(self, cfg, w, kind):
        super().__init__()
        self.kind = kind
        names = ["dec1", "dec2", "dec3"] + ([] if kind == "gan_generator" else ["enc", "mu"])
        names += ["logvar"] if kind == "vae" else []
        self.layers = nn.ModuleDict({n: _linear(w[n + ".w"], w[n + ".b"]) for n in names})

    def decode(self, z):
        h = F.relu(self.layers["dec2"](F.relu(self.layers["dec1"](z))))
        y = self.layers["dec3"](h)
        return torch.tanh(y) if self.kind == "gan_generator" else torch.sigmoid(y)

    def forward(self, x, eps=None):
        if self.kind == "gan_generator":
            return self.decode(x)
        h = F.relu(self.layers["enc"](x))
        z = self.layers["mu"](h)
        if self.kind == "vae":
            z = z + torch.exp(0.5 * self.layers["logvar"](h)) * eps
        return self.decode(z)


def _time_features(t, freqs):
    angles = t[:, None] * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def _conv(w, b, stride=1, padding=1):
    conv = nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], stride=stride, padding=padding)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w))
        conv.bias.copy_(torch.from_numpy(b))
    return conv


class DiffusionMlp(nn.Module):
    """Noise (or velocity) predictor eps(x, t): sinusoidal features of t, concatenated with x, into an MLP."""

    def __init__(self, cfg, w):
        super().__init__()
        self.register_buffer("freqs", torch.from_numpy(time_frequencies(cfg["freqs"])))
        self.fc1 = _linear(w["fc1.w"], w["fc1.b"])
        self.fc2 = _linear(w["fc2.w"], w["fc2.b"])
        self.fc3 = _linear(w["fc3.w"], w["fc3.b"])

    def forward(self, x, t):
        h = torch.cat([x, _time_features(t, self.freqs)], dim=-1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(h)))))


class UNet(nn.Module):
    """One-level U-Net: conv, strided conv down, conv, nearest upsample, skip concat, conv, 1x1 out."""

    def __init__(self, cfg, w):
        super().__init__()
        self.register_buffer("freqs", torch.from_numpy(time_frequencies(cfg["freqs"])))
        self.inc = _conv(w["in.w"], w["in.b"])
        self.down = _conv(w["down.w"], w["down.b"], stride=2)
        self.mid = _conv(w["mid.w"], w["mid.b"])
        self.up = _conv(w["up.w"], w["up.b"])
        self.out = _conv(w["out.w"], w["out.b"], padding=0)
        self.time = _linear(w["time.w"], w["time.b"])

    def forward(self, x, t):
        e1 = F.relu(self.inc(x)) + self.time(_time_features(t, self.freqs))[:, :, None, None]
        m = F.relu(self.mid(F.relu(self.down(e1))))
        u = F.interpolate(m, scale_factor=2, mode="nearest")
        return self.out(F.relu(self.up(torch.cat([u, e1], dim=1))))


class Gcn(nn.Module):
    """Two graph convolutions, H' = A_hat H W + b, with a dense normalized adjacency input."""

    def __init__(self, cfg, w):
        super().__init__()
        self.gc1 = _linear(w["gc1.w"], w["gc1.b"])
        self.gc2 = _linear(w["gc2.w"], w["gc2.b"])

    def forward(self, x, a_hat):
        h = F.relu(self.gc1(a_hat @ x))
        return self.gc2(a_hat @ h)


class TwoTower(nn.Module):
    """User and item MLP towers; the score is the dot product of their embeddings."""

    def __init__(self, cfg, w):
        super().__init__()
        self.layers = nn.ModuleDict({n: _linear(w[n + ".w"], w[n + ".b"]) for n in ("user1", "user2", "item1", "item2")})

    def forward(self, user, item):
        u = self.layers["user2"](F.relu(self.layers["user1"](user)))
        v = self.layers["item2"](F.relu(self.layers["item1"](item)))
        return (u * v).sum(-1)


class Clip(nn.Module):
    """CNN image tower and embedding-bag text tower, L2-normalized; logits are image x text similarities."""

    def __init__(self, cfg, w):
        super().__init__()
        self.conv = _conv(w["conv.w"], w["conv.b"])
        self.img = _linear(w["img.w"], w["img.b"])
        self.tok = nn.Embedding.from_pretrained(torch.from_numpy(w["tok"]), freeze=True)
        self.txt = _linear(w["txt.w"], w["txt.b"])

    def forward(self, image, tokens):
        i = self.img(torch.flatten(F.max_pool2d(F.relu(self.conv(image)), 2), 1))
        t = self.txt(self.tok(tokens).sum(1))
        i = i / torch.sqrt((i * i).sum(-1, keepdim=True))
        t = t / torch.sqrt((t * t).sum(-1, keepdim=True))
        return 10.0 * i @ t.T


class Moe(nn.Module):
    """Mixture of experts: softmax router, top-k experts per token with renormalized gates, dense experts."""

    def __init__(self, cfg, w):
        super().__init__()
        self.k = cfg["k"]
        self.router = _param(w["router.w"])
        self.experts = nn.ModuleList(
            nn.ModuleList([_linear(w[f"expert{e}.w1"], w[f"expert{e}.b1"]), _linear(w[f"expert{e}.w2"], w[f"expert{e}.b2"])])
            for e in range(cfg["experts"])
        )

    def forward(self, x):
        probs = F.softmax(x @ self.router, dim=-1)
        top, index = torch.topk(probs, self.k, dim=-1)
        gates = top / top.sum(-1, keepdim=True)
        experts = torch.arange(len(self.experts), dtype=index.dtype)
        combine = (gates[..., None] * (index[..., None] == experts).to(x.dtype)).sum(-2)
        out = torch.zeros_like(x)
        for e, (fc1, fc2) in enumerate(self.experts):
            out = out + combine[..., e : e + 1] * fc2(F.relu(fc1(x)))
        return out


_CLASSES = {
    "mlp": Mlp,
    "cnn": Cnn,
    "transformer_block": TransformerBlock,
    "layernorm_gelu": LayerNormGelu,
    "vit": Vit,
    "encoder": lambda cfg, w: TokenTransformer(cfg, w, causal=False),
    "tiny_gpt": lambda cfg, w: TokenTransformer(cfg, w, causal=True),
    "rnn": lambda cfg, w: Recurrent(cfg, w, lstm=False),
    "lstm": lambda cfg, w: Recurrent(cfg, w, lstm=True),
    "ssm": Ssm,
    "autoencoder": lambda cfg, w: Generative(cfg, w, "autoencoder"),
    "vae": lambda cfg, w: Generative(cfg, w, "vae"),
    "gan_generator": lambda cfg, w: Generative(cfg, w, "gan_generator"),
    "diffusion_mlp": DiffusionMlp,
    "unet": UNet,
    "gcn": Gcn,
    "two_tower": TwoTower,
    "clip": Clip,
    "moe": Moe,
}


def build(model, size):
    return _CLASSES[model](CONFIGS[model][size], weights(model, size)).eval()
