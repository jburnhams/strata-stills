"""auto8's model: a small network that looks at our neutral picture and at the look's own render of it (128 px of each, with the picture's features) and answers with one 3D lookup table,
applied to that render at full size. A picture with a real face then gets the face treatment: auto5's face anchor, and face first (face_first.py) with a skin target trained on THIS model's own output.
The network was trained on the person's catalogue, on the shoots not held out (docs/progress.md 2026-12-25); its weights are private, in the look bundle
(LUT_FILE and SKIN_FILE, added by scripts/export_look_bundle.py --add-lut) and are no part of the other versions, so adding or replacing them changes no other picture."""

import cv2
import numpy as np

LUT_FILE = "lut-net.pt"
SKIN_FILE = "lut-skin.pkl"  # dict(models, glob, local): face first's step for this model
FILES = (LUT_FILE, SKIN_FILE)  # auto8 needs both
SIDE = 128  # what the network sees


def _net(cfg, n_feats):
    """The architecture the weights were trained in (ConvNeXt-Tiny; the parameter names are the training script's). No ImageNet download: every weight comes from the file."""
    import torch
    import torchvision
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            body = torchvision.models.convnext_tiny(weights=None)
            body.classifier[2] = nn.Identity()
            first = body.features[0][0]
            body.features[0][0] = nn.Conv2d(
                6, first.out_channels, first.kernel_size, first.stride, first.padding
            )  # two pictures
            self.body = body
            self.head = nn.Sequential(
                nn.Linear(768 + n_feats, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, cfg["basis"])
            )
            n = cfg["size"]
            self.register_buffer("identity", torch.zeros(3, n, n, n))
            self.basis = nn.Parameter(torch.zeros(cfg["basis"], 3, n, n, n))
            self.shared = nn.Parameter(torch.zeros(3, n, n, n))
            self.register_buffer("mean", torch.zeros(3, 1, 1))
            self.register_buffer("std", torch.ones(3, 1, 1))

        def forward(self, pictures, feats):  # pictures: (n,3,h,w) rgb 0..1 each -> (n,3,N,N,N) lookup tables
            x = torch.cat([(p - self.mean) / self.std for p in pictures], 1)
            weights = self.head(torch.cat([self.body(x), feats], 1))
            return self.identity + self.shared + torch.einsum("nk,kcxyz->ncxyz", weights, self.basis)

    return Net()


def load(path, dev):
    """The saved model: {net, mu, sd, dev}."""
    import torch

    z = torch.load(path, map_location=dev, weights_only=True)
    net = _net(z["cfg"], len(z["mu"]))
    net.load_state_dict(z["state"])
    return dict(net=net.to(dev).eval(), mu=z["mu"].cpu().numpy(), sd=z["sd"].cpu().numpy(), dev=dev)


def thumb(bgr):
    """A picture as the network sees it: squeezed to SIDE x SIDE."""
    return cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def predict(m, neu_thumb, base_thumb, x):
    """The lookup table (3 [r,g,b], B, G, R; values 0..1) for a picture: the two thumbs (uint8 BGR, `thumb`) and its feature row."""
    import torch

    tensor = lambda a: torch.from_numpy(a[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(m["dev"]) / 255
    feats = np.nan_to_num((np.asarray(x, np.float32) - m["mu"]) / m["sd"]).clip(-5, 5).astype(np.float32)
    with torch.no_grad():
        return (
            m["net"]([tensor(neu_thumb), tensor(base_thumb)], torch.from_numpy(feats)[None].to(m["dev"]))[0]
            .cpu()
            .numpy()
        )


def _apply_torch(bgr, table, dev):
    import torch

    x = torch.from_numpy(bgr[..., ::-1].copy()).to(dev).float() / 255
    t = torch.from_numpy(np.ascontiguousarray(table)).to(dev).float()[None]
    y = torch.nn.functional.grid_sample(t, x[None, None] * 2 - 1, align_corners=True)[0, :, 0].permute(1, 2, 0)
    return (y.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()[..., ::-1].copy()


def apply(bgr, table, gpu=False):
    """`bgr` (uint8) through the table, every pixel interpolated between the eight entries around it (so a gradient stays a gradient: no bands)."""
    if gpu:
        return _apply_torch(bgr, table, "cuda")
    n = table.shape[-1]
    lut = np.moveaxis(table, 0, -1).astype(np.float32)  # [B, G, R, rgb]
    out = np.empty_like(bgr)
    for top in range(0, bgr.shape[0], 512):  # in strips: a 48 MP picture's eight corners at once are gigabytes
        pos = bgr[top : top + 512].astype(np.float32) * ((n - 1) / 255)
        low = np.minimum(pos.astype(np.int32), n - 2)
        frac = pos - low
        b, g, r = low[..., 0], low[..., 1], low[..., 2]
        acc = np.zeros(pos.shape, np.float32)
        for db in (0, 1):
            for dg in (0, 1):
                for dr in (0, 1):
                    w = (
                        (frac[..., 0] if db else 1 - frac[..., 0])
                        * (frac[..., 1] if dg else 1 - frac[..., 1])
                        * (frac[..., 2] if dr else 1 - frac[..., 2])
                    )
                    acc += w[..., None] * lut[b + db, g + dg, r + dr]
        out[top : top + 512] = (np.clip(acc[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    return out
