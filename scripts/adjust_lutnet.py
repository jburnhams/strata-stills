"""A larger image-adaptive LUT model: a pretrained backbone and the shot features predict the weights of a few basis 3D LUTs, which are applied to our neutral or to auto5.
PRIVATE: the data and the weights are the person's own pictures; keep --data outside the repository.

  python scripts/adjust_lutnet.py prepare --live <checkout> --yardstick <out/consistency_20261224> --data <data>   (CPU: auto5 thumbs of every training pair)
  python scripts/adjust_lutnet.py sweep --data <data>      (inputs, backbones, size and training-set size, chosen on validation shoots; GPU on a strata-models lease)
  python scripts/adjust_lutnet.py test --data <data>       (the chosen models on the 1,200 random held-out pictures and the 36 of the adjust experiment)

Test shoots are lr_look.test_shoot's (the look never trained on them); validation shoots are a further tenth of the rest. All at 128 px, like the yardstick."""

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_experiment as E


def prepare(args):
    import lr_dataset as D
    import lr_look as K

    from stratastills import look, nsfw
    from stratastills.look import apply as A

    D.OUT = os.path.join(args.live, "candidates", "personal")

    def cached_mask(
        paths,
    ):  # the scores already in the nudity filter's cache; a stat of every final on the share takes minutes
        nsfw._load()
        known = {}
        for k, v in nsfw._cache.items():
            p = k.split("|")[1]
            known[p] = max(known.get(p, 0), v[0])
        return np.array([known.get(os.path.abspath(p), 0) >= nsfw.threshold() for p in paths])

    K._flagged_mask = cached_mask
    rows, X, names, Y, idx, G = K.load()
    row_of = {int(i): r for r, i in enumerate(idx)}
    z = [np.load(f) for f in sorted(glob.glob(os.path.join(D.OUT, "nthumbs", "t*.npz")))]
    neu, fin, ids = (np.concatenate([a[k] for a in z]) for k in ("neu", "fin", "idx"))
    keep = [k for k, i in enumerate(ids) if int(i) in row_of and not K.test_shoot(G[row_of[int(i)]])]
    rs = [row_of[int(ids[k])] for k in keep]
    b = look.bundle()
    assert b.names == names
    P = A.predict(b.look(), X[rs])
    a5 = np.zeros((len(keep), 128, 128, 3), np.uint8)
    path = os.path.join(args.data, "lutnet")
    os.makedirs(path, exist_ok=True)
    t = time.time()
    for n, (k, r) in enumerate(zip(keep, rs)):
        a5[n] = A.apply_look(
            neu[k], P[n], dict(zip(names, X[r])), colour=look.neutral_params(neu[k], X[r], b), gpu=False
        )[0]
        if n % 1000 == 0:
            print(n, len(keep), round(time.time() - t), flush=True)
    val = np.array([int(hashlib.sha1(("val" + G[r]).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.1 for r in rs])
    np.savez(
        os.path.join(path, "train.npz"),
        neu=neu[keep],
        a5=a5,
        fin=fin[keep],
        x=X[rs],
        shoot=np.array([G[r] for r in rs]),
        val=val,
    )
    # the test pictures: the yardstick's random 1,200, and the adjust experiment's 36 from their own renders
    h = np.load(os.path.join(args.yardstick, "heldout.npz"))
    sel = np.load(os.path.join(args.yardstick, "sel.npy"))
    sample = json.load(open(os.path.join(args.data, "pictures", "sample.json")))
    small = lambda pid, name: cv2.resize(
        cv2.imread(os.path.join(args.data, "pictures", pid, name + ".png")), (128, 128), interpolation=cv2.INTER_AREA
    )
    test = dict(
        random=(h["neu"][sel], h["a5"][sel], h["fin"][sel], X[[row_of[int(i)] for i in h["ids"][sel]]]),
        sample=tuple(np.stack([small(r["pid"], n) for r in sample]) for n in ("neutral", "auto5", "final"))
        + (X[[row_of[r["catalogue"]] for r in sample]],),
    )
    np.savez(
        os.path.join(path, "test.npz"),
        **{f"{k}_{n}": v for k, t_ in test.items() for n, v in zip(("neu", "a5", "fin", "x"), t_)},
    )
    print("train", int((~val).sum()), "val", int(val.sum()), "test", len(sel), len(sample))


def de_all(a, b):
    """dE2000 of each uint8 BGR pair, as adjust_experiment.error measures it."""
    f = lambda x: E.lab(x[..., ::-1].astype(np.float32) / 255)
    return np.array([E.de2000(f(p), f(q)) for p, q in zip(a, b)])


def best_de(out, fin):
    """The error of the answer, or of the nearest of several (n, k, h, w, 3): what a perfect chooser would get."""
    if out.ndim == 4:
        return de_all(out, fin)
    return np.min([de_all(out[:, i], fin) for i in range(out.shape[1])], axis=0)


GRID = (6, 8, 8)  # tone, down, across


def luma(x):
    return (x * x.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)


def blur(y, sigma):
    import torchvision

    k = 2 * int(2 * sigma) + 1
    return torchvision.transforms.functional.gaussian_blur(y, [k, k], [sigma, sigma])


class Model:
    def __init__(self, cfg, n_feats):
        import torch
        import torchvision
        from torch import nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                if cfg["backbone"] == "resnet18":
                    body = torchvision.models.resnet18(weights="IMAGENET1K_V1")
                    body.fc, wide = nn.Identity(), 512
                else:
                    body = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1")
                    body.classifier[2], wide = nn.Identity(), 768
                if cfg["inputs"] == "both":  # a second picture: the first layer's weights copied for its three channels
                    conv = body.conv1 if cfg["backbone"] == "resnet18" else body.features[0][0]
                    w = conv.weight.data
                    new = nn.Conv2d(
                        6, w.shape[0], conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None
                    )
                    new.weight.data = torch.cat([w, w], 1) / 2
                    if conv.bias is not None:
                        new.bias.data = conv.bias.data
                    if cfg["backbone"] == "resnet18":
                        body.conv1 = new
                    else:
                        body.features[0][0] = new
                self.body = body
                # after the LUT, if asked: a vignette amount, a local contrast ("clarity") amount, and a coarse grid of gains over place and tone
                extra = (
                    2 + GRID[0] * GRID[1] * GRID[2] if any(cfg.get(k) for k in ("vignette", "clarity", "grid")) else 0
                )
                self.head = nn.Sequential(
                    nn.Linear(wide + n_feats, 256),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, cfg.get("hyps", 1) * (cfg["basis"] + extra)),
                )
                with torch.no_grad():
                    self.head[-1].weight[cfg["basis"] :] *= 0.01
                    self.head[-1].bias[cfg["basis"] :] = 0
                if extra:
                    self.midpoint = nn.Parameter(torch.tensor(0.6))
                n = cfg["size"]
                g = torch.linspace(0, 1, n)
                self.register_buffer("identity", torch.stack(torch.meshgrid(g, g, g, indexing="ij")[::-1]))
                self.basis = nn.Parameter(torch.randn(cfg["basis"], 3, n, n, n) * 0.01)
                self.shared = nn.Parameter(torch.zeros(3, n, n, n))
                self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
                self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

            def forward(self, imgs, feats, base):  # imgs: list of (n,3,h,w) rgb 0..1; base (n,3,h,w)
                x = torch.cat([(i - self.mean) / self.std for i in imgs], 1)
                got = self.head(torch.cat([self.body(x), feats], 1)).float()
                k = cfg.get("hyps", 1)  # several answers for one picture: each its own weights, from the one look at it
                if k > 1:
                    got, base = got.reshape(len(got) * k, -1), base.repeat_interleave(k, 0)
                w, rest = got[:, : cfg["basis"]], got[:, cfg["basis"] :]
                lut = self.identity + self.shared + torch.einsum("nk,kcxyz->ncxyz", w.float(), self.basis)
                grid = base.permute(0, 2, 3, 1)[:, None] * 2 - 1
                out = torch.nn.functional.grid_sample(lut, grid.float(), align_corners=True)[:, :, 0]
                if not rest.shape[1]:
                    return out.unflatten(0, (-1, k)) if k > 1 else out
                self.vignette = rest[:, 0]
                if cfg.get("grid"):
                    out = out * 2 ** self.local_gain(out, rest[:, 2:])
                if cfg.get("clarity"):
                    y = luma(out)
                    out = out + rest[:, 1].clamp(-1, 1)[:, None, None, None] * (y - blur(y, out.shape[-1] / 16))
                if cfg.get(
                    "vignette"
                ):  # the pictures are cut to the person's crop, as Lightroom's post-crop vignette is
                    h, wd = out.shape[-2:]
                    yy, xx = torch.meshgrid(
                        torch.linspace(-1, 1, h, device=out.device),
                        torch.linspace(-1, 1, wd, device=out.device),
                        indexing="ij",
                    )
                    fall = ((torch.hypot(xx, yy) - self.midpoint) / (1.414 - self.midpoint).clamp(min=0.2)).clamp(
                        0, 1
                    ) ** 2
                    out = out * (1 + rest[:, 0].clamp(-1, 1)[:, None, None, None] * fall)
                return out

            def local_gain(self, out, flat):  # stops, read from the grid at each pixel's place and tone
                n, _, h, wd = out.shape
                cells = flat.view(n, 1, *GRID)
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, h, device=out.device),
                    torch.linspace(-1, 1, wd, device=out.device),
                    indexing="ij",
                )
                z = luma(out)[:, 0].clamp(0, 1) * 2 - 1
                at = torch.stack([xx.expand(n, h, wd), yy.expand(n, h, wd), z], -1)[:, None]
                return torch.nn.functional.grid_sample(cells, at.float(), align_corners=True, padding_mode="border")[
                    :, :, 0
                ].clamp(-1.5, 1.5)

        self.net = Net()
        self.cfg = cfg


def tensors(d, prefix, dev):
    import torch

    get = lambda k: torch.from_numpy(d[prefix + k][..., ::-1].copy()).permute(0, 3, 1, 2)  # uint8 rgb, on the CPU
    return {k: get(k) for k in ("neu", "a5", "fin")}


def batch_of(t, b, cfg, dev, train):
    import torch

    pics = {k: t[k][b].to(dev).float() / 255 for k in t}
    if train:  # the same flip and crop for every picture of a pair
        if torch.rand(1) < 0.5:
            pics = {k: v.flip(-1) for k, v in pics.items()}
        s = int(torch.randint(96, 129, (1,)))
        y, x = (int(torch.randint(0, 129 - s, (1,))) for _ in range(2))
        pics = {
            k: torch.nn.functional.interpolate(v[..., y : y + s, x : x + s], 128, mode="bilinear", align_corners=False)
            for k, v in pics.items()
        }
    base = pics["neu" if cfg["inputs"] == "neu" else "a5"]
    imgs = [pics["neu"], pics["a5"]] if cfg["inputs"] == "both" else [base]
    return imgs, base, pics["fin"]


def loss_of(out, fin, each=False):
    import torch

    M = torch.tensor(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
        device=out.device,
    ) / torch.tensor([[0.95047], [1.0], [1.08883]], device=out.device)

    def lab(x):
        x = torch.nn.functional.avg_pool2d(x.float().clamp(1e-4, 1), 2).permute(0, 2, 3, 1)
        lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        t = lin @ M.T
        f = torch.where(t > 0.008856, t.clamp(min=0.008856) ** (1 / 3), 7.787 * t + 16 / 116)
        return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

    a, b = lab(out), lab(fin)
    C = torch.hypot(b[..., 1], b[..., 2])
    w = 1 / (1 + 0.045 * C)
    d = a - b
    SL = 1 + 0.015 * (b[..., 0] - 50) ** 2 / torch.sqrt(20 + (b[..., 0] - 50) ** 2)
    return torch.sqrt((d[..., 0] / SL) ** 2 + (w * d[..., 1]) ** 2 + (w * d[..., 2]) ** 2 + 0.5).mean(
        (1, 2) if each else (0, 1, 2)
    )


def outputs(model, t, feats, dev, ix=None):
    import torch

    model.net.eval()
    out = []
    ix = torch.arange(len(feats)) if ix is None else ix
    with torch.no_grad():
        for b in ix.split(128):
            imgs, base, _ = batch_of(t, b, model.cfg, dev, False)
            y = model.net(imgs, feats[b].to(dev), base).clamp(0, 1)
            out.append((y * 255 + 0.5).byte().movedim(-3, -1).cpu().numpy()[..., ::-1])
    return np.concatenate(out)


def data_of(args):
    d = np.load(os.path.join(args.data, "lutnet", "train.npz"))
    mu, sd = np.nanmean(d["x"], 0), np.nanstd(d["x"], 0) + 1e-6
    norm = lambda x: np.nan_to_num((x - mu) / sd).clip(-5, 5).astype(np.float32)
    return d, norm


def train(cfg, d, t, feats, dev, val_ix, train_ix, epochs=30, labels=None):
    import torch

    torch.manual_seed(1)
    model = Model(cfg, feats.shape[1])
    net = model.net.to(dev)
    lutp = [net.basis, net.shared]
    opt = torch.optim.AdamW(
        [
            dict(params=net.body.parameters(), lr=cfg.get("lr_body", 1e-4)),
            dict(params=net.head.parameters(), lr=1e-3),
            dict(params=lutp, lr=4e-3),
        ],
        weight_decay=0.05,
    )
    bs = 96
    steps = max(1, len(train_ix) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, [cfg.get("lr_body", 1e-4) * 2, 2e-3, 8e-3], total_steps=epochs * steps
    )
    smooth = lambda r: sum((r.diff(n=2, dim=k) ** 2).mean() for k in (-1, -2, -3))
    best, state, curve = 1e9, None, []
    for ep in range(epochs):
        net.train()
        for b in train_ix[torch.randperm(len(train_ix))].split(bs)[:steps]:
            imgs, base, fin = batch_of(t, b, cfg, dev, True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                y = net(imgs, feats[b].to(dev), base)
            k = cfg.get("hyps", 1)
            if k > 1:  # only the nearest answer is held to the final (the others a little, so that none is left unused)
                per = torch.stack([loss_of(y[:, i], fin, each=True) for i in range(k)], 1)
                fit = 0.95 * per.min(1).values.mean() + 0.05 * per.mean()
            else:
                fit = loss_of(y, fin)
            loss = fit + 20 * (smooth(net.basis) + smooth(net.shared))
            if cfg.get("aux"):  # supervised by the export's own vignette setting
                loss = loss + cfg["aux"] * ((net.vignette - labels[b].to(dev)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        if ep % 3 == 2 or ep == epochs - 1:
            v = float(best_de(outputs(model, t, feats, dev, val_ix), d["fin"][val_ix.numpy()]).mean())
            curve.append((ep + 1, v))
            if v < best:
                best, state = v, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    return model, best, curve


BASE = dict(inputs="both", backbone="resnet18", basis=12, size=17)


def sweep(args):
    import torch
    from strata_python.clients import models as sm

    lease = sm.acquire("strata-stills", vram_gb=3.5, priority="low", note="adjust experiment: LUT model training")
    try:
        torch.cuda.set_per_process_memory_fraction(3.5e9 / torch.cuda.get_device_properties(0).total_memory)
        dev = torch.device("cuda")
        d, norm = data_of(args)
        t = tensors(d, "", dev)
        feats = torch.from_numpy(norm(d["x"]))
        val = np.flatnonzero(d["val"])
        tr = np.flatnonzero(~d["val"])
        val_ix, tr_ix = torch.from_numpy(val), torch.from_numpy(tr)
        path = os.path.join(args.data, "lutnet", "sweep.json")
        results = json.load(open(path)) if os.path.exists(path) else {}
        shoots = np.random.default_rng(3).permutation(np.unique(d["shoot"][tr]))
        counts = np.cumsum([(d["shoot"][tr] == s).sum() for s in shoots])

        def part(share):  # whole shoots, nested
            n = np.searchsorted(counts, share * len(tr)) + 1
            return torch.from_numpy(tr[np.isin(d["shoot"][tr], shoots[:n])])

        runs = dict(
            neu=dict(BASE, inputs="neu"),
            a5=dict(BASE, inputs="a5"),
            both=BASE,
            convnext=dict(BASE, backbone="convnext_tiny", lr_body=5e-5),
            basis4=dict(BASE, basis=4),
            basis32=dict(BASE, basis=32),
            size33=dict(BASE, size=33),
        )
        curve = {f"data{int(s * 100)}": (BASE, s) for s in (0.125, 0.25, 0.5)}
        for name, (cfg, share) in {**{k: (v, 1.0) for k, v in runs.items()}, **curve}.items():
            if name in results:
                continue
            ix = part(share) if share < 1 else tr_ix
            # a smaller set gets more epochs: the same number of steps
            started = time.time()
            model, best, c = train(cfg, d, t, feats, dev, val_ix, ix, epochs=int(30 / max(share, 0.25)))
            sample = torch.from_numpy(np.random.default_rng(5).choice(ix.numpy(), min(1000, len(ix)), replace=False))
            on_train = float(de_all(outputs(model, t, feats, dev, sample), d["fin"][sample.numpy()]).mean())
            torch.save(dict(cfg=cfg, state=model.net.state_dict()), os.path.join(args.data, "lutnet", name + ".pt"))
            results[name] = dict(
                cfg=cfg, n=len(ix), val=best, train=on_train, curve=c, seconds=round(time.time() - started)
            )
            json.dump(results, open(path, "w"), indent=1)
            print(
                name,
                results[name]["n"],
                "val",
                round(best, 3),
                "train",
                round(on_train, 3),
                results[name]["seconds"],
                "s",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        print("val auto5", de_all(d["a5"][val], d["fin"][val]).mean(), flush=True)
    finally:
        lease.release()


def labels_of(args, d):
    """Each training row's post-crop vignette amount (-1..1 of 100) from its export, in train.npz's order."""
    import lr_dataset as D
    import lr_look as K

    D.OUT = os.path.join(args.live, "candidates", "personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    by_features = {X[r].tobytes(): i for r, i in enumerate(idx)}
    got = [
        float(str(rows[by_features[x.tobytes()]].get("PostCropVignetteAmount", 0)).replace("+", "")) / 100
        for x in d["x"]
    ]
    return np.array(got, np.float32)


def stages(args):
    """Vignette, clarity and the local grid after the LUT, one at a time and together, on the same validation shoots."""
    import torch
    from strata_python.clients import models as sm

    d, norm = data_of(args)
    lab = torch.from_numpy(labels_of(args, d))
    lease = sm.acquire("strata-stills", vram_gb=3.5, priority="low", note="adjust experiment: LUT model stages")
    try:
        torch.cuda.set_per_process_memory_fraction(3.5e9 / torch.cuda.get_device_properties(0).total_memory)
        dev = torch.device("cuda")
        t = tensors(d, "", dev)
        feats = torch.from_numpy(norm(d["x"]))
        val_ix, tr_ix = torch.from_numpy(np.flatnonzero(d["val"])), torch.from_numpy(np.flatnonzero(~d["val"]))
        path = os.path.join(args.data, "lutnet", "stages.json")
        results = json.load(open(path)) if os.path.exists(path) else {}
        runs = dict(
            vig=dict(BASE, vignette=True),
            vig_sup=dict(BASE, vignette=True, aux=10.0),
            clarity=dict(BASE, clarity=True),
            grid=dict(BASE, grid=True),
            all=dict(BASE, vignette=True, aux=10.0, clarity=True, grid=True),
        )
        for name, cfg in runs.items():
            if name in results:
                continue
            started = time.time()
            model, best, c = train(cfg, d, t, feats, dev, val_ix, tr_ix, labels=lab)
            torch.save(dict(cfg=cfg, state=model.net.state_dict()), os.path.join(args.data, "lutnet", name + ".pt"))
            results[name] = dict(cfg=cfg, n=len(tr_ix), val=best, curve=c, seconds=round(time.time() - started))
            json.dump(results, open(path, "w"), indent=1)
            print(name, "val", round(best, 3), results[name]["seconds"], "s", flush=True)
            del model
            torch.cuda.empty_cache()
    finally:
        lease.release()


CONVNEXT = dict(BASE, backbone="convnext_tiny", lr_body=5e-5)


def clean(args):
    """One configuration (--run) on the training shoots without the pairs adjust_pairs.py excluded."""
    import torch
    from strata_python.clients import models as sm

    d, norm = data_of(args)
    keep = kept(args, d)
    cfg = dict(
        base=BASE,
        grid=dict(BASE, grid=True),
        hyp3=dict(BASE, hyps=3),
        hyp5=dict(BASE, hyps=5),
        fold0=CONVNEXT,
        fold1=CONVNEXT,
    )[args.run]
    lease = sm.acquire(
        "strata-stills", vram_gb=3.5, priority="low", note="adjust experiment: LUT model without bad pairs"
    )
    try:
        torch.cuda.set_per_process_memory_fraction(3.5e9 / torch.cuda.get_device_properties(0).total_memory)
        dev = torch.device("cuda")
        t = tensors(d, "", dev)
        feats = torch.from_numpy(norm(d["x"]))
        val_ix, tr_ix = (
            torch.from_numpy(np.flatnonzero(d["val"] & keep)),
            torch.from_numpy(np.flatnonzero(~d["val"] & keep)),
        )
        epochs = 30
        if args.run.startswith("fold"):  # for out-of-fold answers: half the shoots, trained on as many steps
            shoots = np.random.default_rng(7).permutation(np.unique(d["shoot"][tr_ix.numpy()]))
            half = np.isin(d["shoot"], shoots[int(args.run[-1]) :: 2])
            tr_ix, epochs = tr_ix[torch.from_numpy(half[tr_ix.numpy()])], 60
        started = time.time()
        model, best, curve = train(cfg, d, t, feats, dev, val_ix, tr_ix, epochs=epochs)
        torch.save(
            dict(cfg=cfg, state=model.net.state_dict()), os.path.join(args.data, "lutnet", f"clean_{args.run}.pt")
        )
        json.dump(
            dict(cfg=cfg, n=len(tr_ix), n_val=len(val_ix), val=best, curve=curve, seconds=round(time.time() - started)),
            open(os.path.join(args.data, "lutnet", f"clean_{args.run}.json"), "w"),
        )
        print(args.run, "val", round(best, 3), len(tr_ix), flush=True)
    finally:
        lease.release()


def kept(args, d):
    """Which training rows are not an excluded pair, in train.npz's order."""
    import lr_dataset as D
    import lr_look as K

    D.OUT = os.path.join(args.live, "candidates", "personal")
    K._flagged_mask = lambda paths: np.zeros(len(paths), bool)
    rows, X, names, Y, idx, G = K.load()
    by_features = {X[r].tobytes(): i for r, i in enumerate(idx)}
    bad = {int(i) for i in json.load(open(os.path.join(args.data, "pairs", "exclude.json")))}
    keep = np.array([by_features[x.tobytes()] not in bad for x in d["x"]])
    print("training and validation rows excluded:", int((~keep).sum()), "of", len(keep), flush=True)
    return keep


def test(args):
    import torch

    dev = torch.device("cpu")
    d, norm = data_of(args)
    z = np.load(os.path.join(args.data, "lutnet", "test.npz"))
    sweep_ = json.load(open(os.path.join(args.data, "lutnet", "sweep.json")))
    path = os.path.join(args.data, "lutnet", "stages.json")
    if os.path.exists(path):
        sweep_.update(json.load(open(path)))
    names = [n for n in sweep_ if not n.startswith("data")]
    chosen = min(names, key=lambda n: sweep_[n]["val"])  # by validation, never by the test pictures
    out = dict(chosen=chosen, val={n: sweep_[n]["val"] for n in sweep_})
    for name in [chosen] + [f"data{s}" for s in (12, 25, 50)] + [n for n in names if n != chosen]:
        if not os.path.exists(os.path.join(args.data, "lutnet", name + ".pt")):
            continue
        saved = torch.load(os.path.join(args.data, "lutnet", name + ".pt"), map_location="cpu")
        model = Model(saved["cfg"], z["random_x"].shape[1])
        model.net.load_state_dict(saved["state"])
        for which in ("random", "sample"):
            t = tensors(z, which + "_", dev)
            v = de_all(outputs(model, t, torch.from_numpy(norm(z[which + "_x"])), dev), z[which + "_fin"])
            a = de_all(z[which + "_a5"], z[which + "_fin"])
            out.setdefault(which, {})[name] = dict(
                mean=float(v.mean()),
                median=float(np.median(v)),
                better=float((v < a - 0.5).mean()),
                worse=float((v > a + 0.5).mean()),
                p90=float(np.percentile(v, 90)),
            )
            out[which]["auto5"] = dict(
                mean=float(a.mean()), median=float(np.median(a)), p90=float(np.percentile(a, 90))
            )
            if which == "sample" and name == chosen:
                out["per_picture"] = v.round(3).tolist()
        print(name, {w: out[w][name] for w in ("random", "sample")}, flush=True)
        json.dump(out, open(os.path.join(args.data, "lutnet", "test.json"), "w"), indent=1)
    print("auto5", {w: out[w]["auto5"] for w in ("random", "sample")})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prepare", "sweep", "stages", "test", "clean"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--live")
    ap.add_argument("--yardstick")
    ap.add_argument("--run", choices=["base", "grid", "hyp3", "hyp5", "fold0", "fold1"])
    args = ap.parse_args()
    dict(prepare=prepare, sweep=sweep, stages=stages, test=test, clean=clean)[args.step](args)


if __name__ == "__main__":
    main()
