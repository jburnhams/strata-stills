"""Cheap tests of ideas on a frozen backbone: the trained LUT model's picture features are computed once, then only its small head and LUTs are trained again.

  python scripts/adjust_heads.py --data <data> --yardstick <out/consistency_20261224>     (needs the "both" model, misses/x.npy, pairs/exclude.json)

same: the head again, the control. shoot: also given the mean features of the shoot. weighted: the loss weighs pictures auto5 misses more. groups: one head per light (tungsten, dim, the rest)."""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
import adjust_lutnet as N


def embed(model, t, dev):
    import torch

    model.net.eval()
    got = []
    with torch.no_grad():
        for b in torch.arange(len(t["a5"])).split(128):
            imgs, _, _ = N.batch_of(t, b, model.cfg, dev, False)
            got.append(model.net.body(torch.cat([(i - model.net.mean) / model.net.std for i in imgs], 1)).float().cpu())
    return torch.cat(got)


def shoot_mean(F, shoots):
    import torch

    out = torch.zeros_like(F)
    for s in np.unique(shoots):
        m = torch.from_numpy(shoots == s)
        out[m] = F[m].mean(0)
    return out


def main():
    import torch
    from strata_python.clients import models as sm
    from torch import nn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--yardstick", required=True)
    args = ap.parse_args()
    d, norm = N.data_of(args)
    train = {k: d[k] for k in ("neu", "a5", "fin", "x", "shoot", "val")}
    h = np.load(os.path.join(args.yardstick, "heldout.npz"))
    meta = json.load(open(os.path.join(args.yardstick, "heldout_meta.json")))
    bad = {int(i) for i in json.load(open(os.path.join(args.data, "pairs", "exclude.json")))}
    ok = np.array([int(i) not in bad for i in h["ids"]])
    test = {k: h[k][ok] for k in ("neu", "a5", "fin")}
    test["x"] = np.load(os.path.join(args.data, "misses", "x.npy"))[ok]
    test["shoot"] = np.array([m["shoot"] for m, o in zip(meta, ok) if o])
    names = json.load(open(os.path.join(args.data, "misses", "records.json")))["names"]
    col = lambda a, n: a["x"][:, names.index(n)]

    def light(a):
        warm = col(a, "meta:Composite:RedBalance") / col(a, "meta:Composite:BlueBalance") < 0.9
        return np.where(warm, 0, np.where(col(a, "lv") < 7, 1, 2))

    saved = torch.load(os.path.join(args.data, "lutnet", "both.pt"), map_location="cpu")
    model = N.Model(saved["cfg"], train["x"].shape[1])
    model.net.load_state_dict(saved["state"])
    lease = sm.acquire("strata-stills", vram_gb=3.5, priority="low", note="adjust experiment: heads on frozen features")
    try:
        torch.cuda.set_per_process_memory_fraction(3.5e9 / torch.cuda.get_device_properties(0).total_memory)
        dev = torch.device("cuda")
        net = model.net.to(dev)
        data = {}
        for name, a in (("train", train), ("test", test)):
            t = N.tensors(a, "", dev)
            F = torch.cat([embed(model, t, dev), torch.from_numpy(norm(a["x"]))], 1)
            data[name] = dict(
                t=t, F=F, S=shoot_mean(F, a["shoot"]), a5=N.de_all(a["a5"], a["fin"]), light=light(a), fin=a["fin"]
            )
        tr, te = data["train"], data["test"]
        keep = np.ones(len(train["val"]), bool)
        val_ix = torch.from_numpy(np.flatnonzero(train["val"]))
        fit_ix = torch.from_numpy(np.flatnonzero(~train["val"] & keep))

        def lut(head, basis, shared, F, t, b):
            base = t["a5"][b].to(dev).float() / 255
            L = net.identity + shared + torch.einsum("nk,kcxyz->ncxyz", head(F[b].to(dev)), basis)
            return torch.nn.functional.grid_sample(L, base.permute(0, 2, 3, 1)[:, None] * 2 - 1, align_corners=True)[
                :, :, 0
            ], t["fin"][b].to(dev).float() / 255

        def errors(p, part, ix, feats):
            out = []
            p[0].eval()
            with torch.no_grad():
                for b in ix.split(256):
                    y, _ = lut(*p, feats, part["t"], b)
                    out.append((y.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy()[..., ::-1])
            return N.de_all(np.concatenate(out), part["fin"][ix.numpy()])

        def fit(ix, feats, weight=None, epochs=40):
            torch.manual_seed(1)
            head = nn.Sequential(
                nn.Linear(feats.shape[1], 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, net.basis.shape[0])
            ).to(dev)
            basis, shared = (nn.Parameter(p.detach().clone()) for p in (net.basis, net.shared))
            opt = torch.optim.AdamW(
                [dict(params=head.parameters(), lr=1e-3), dict(params=[basis, shared], lr=1e-3)], weight_decay=0.05
            )
            best, state = 1e9, None
            for ep in range(epochs):
                head.train()
                for b in ix[torch.randperm(len(ix))].split(96):
                    y, fin = lut(head, basis, shared, feats, tr["t"], b)
                    per = N.loss_of(y, fin, each=True)
                    w = torch.ones_like(per) if weight is None else weight[b].to(dev)
                    loss = (per * w).sum() / w.sum() + 20 * sum(
                        (r.diff(n=2, dim=k) ** 2).mean() for r in (basis, shared) for k in (-1, -2, -3)
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if ep % 4 == 3:
                    v = errors((head, basis, shared), tr, val_ix, feats).mean()
                    if v < best:
                        best, state = (
                            v,
                            (
                                {k: x.clone() for k, x in head.state_dict().items()},
                                basis.detach().clone(),
                                shared.detach().clone(),
                            ),
                        )
            head.load_state_dict(state[0])
            return (head, state[1], state[2]), best

        a5 = te["a5"]
        miss, good = a5 > 10, a5 < 5
        every = torch.arange(len(a5))

        def say(name, e, v):
            print(
                f"{name:9s} val {v:.3f} | test mean {e.mean():.2f}, median {np.median(e):.2f}, p90 {np.percentile(e, 90):.2f}, above 10 {np.mean(e > 10):.1%}; on auto5's misses {e[miss].mean():.2f}; good made worse by > 1 {np.mean(e[good] > a5[good] + 1):.1%}",
                flush=True,
            )

        w = torch.from_numpy(np.clip(tr["a5"] / tr["a5"].mean(), 0.5, 3).astype(np.float32) ** 1.5)
        both = lambda p: torch.cat([p["F"], p["S"]], 1)
        for name, ftr, fte, weight in (
            ("same", tr["F"], te["F"], None),
            ("shoot", both(tr), both(te), None),
            ("weighted", tr["F"], te["F"], w),
        ):
            p, v = fit(fit_ix, ftr, weight)
            say(name, errors(p, te, every, fte), v)
        e, ev = np.zeros(len(a5)), []
        for g, label in enumerate(("tungsten", "dim", "rest")):
            ix = fit_ix[torch.from_numpy(tr["light"][fit_ix.numpy()] == g)]
            p, v = fit(ix, tr["F"], epochs=int(min(120, 40 * len(fit_ix) / max(len(ix), 1))))
            t_ix = torch.from_numpy(np.flatnonzero(te["light"] == g))
            e[t_ix.numpy()] = errors(p, te, t_ix, te["F"])
            mine = e[te["light"] == g]
            print(f"  {label}: {len(ix)} trained, {len(t_ix)} test, mean {mine.mean():.2f}", flush=True)
            ev.append(v)
        say("groups", e, float(np.mean(ev)))
    finally:
        lease.release()


if __name__ == "__main__":
    main()
