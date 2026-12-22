import argparse
import copy
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset

from cyberyuri.maps import LAYER_Y
from cyberyuri.model import FlowModel, count
from cyberyuri.motion import ARC_DIM, CHAIN_DIM, HAZARD_DIM, NOTE_DIM, NOTE_Z, PREFIX, WIN, Batches

EMA = 0.9995


class Stream(Batches, IterableDataset):
    pass


def dodge_loss(pred, real, cond):
    walls = cond[..., NOTE_DIM + 36:NOTE_DIM + 68].unflatten(-1, (4, 2, 4))
    soon = torch.maximum(walls[..., 0], (walls[..., 1] > 0.4).float())[..., 1:3, :].amax((-1, -2))
    follow = 40 * soon * (pred[..., :2] - real[..., :2]).square().sum(-1)
    full, high = walls[..., 0, 0], walls[..., 1, 0]
    x, y, rx, ry = pred[..., 0], pred[..., 1], real[..., 0], real[..., 1]
    left = full[..., 1] * (1 - full[..., 2]) * (rx > 0.05)
    right = full[..., 2] * (1 - full[..., 1]) * (rx < -0.05)
    duck = high[..., 1:3].amax(-1) * (ry < 1.2)
    hinge = (left * (0.13 - x).clamp_min(0).square() + right * (x + 0.13).clamp_min(0).square()
             + duck * (y - 1.15).clamp_min(0).square())
    return follow + 200 * hinge


def bomb_loss(pred, real, cond):
    near = cond[..., NOTE_DIM:NOTE_DIM + 36].unflatten(-1, (4, 3, 3))
    njs, height = cond[..., 126, None, None] * 20, cond[..., 127, None, None] + 1.7
    lift = ((height - 1.8) * 0.5).clamp(-0.2, 0.6)
    x = torch.arange(4, device=cond.device)[:, None] * 0.6 - 0.9
    y = torch.tensor(LAYER_Y, device=cond.device)
    loss = 0
    ahead = -near[..., 0].clamp_min(1e-9).log() / 3
    halfway = lambda m: torch.cat([(m[:, 1:] + m[:, :-1]) / 2, m[:, -1:]], 1)
    for dt, between in ((ahead, False), (ahead - 1 / 60, False), (ahead - 1 / 120, True)):
        z = NOTE_Z + dt * njs
        there = (dt > (0 if between else -1 / 60)) & (z < 1.8)
        at = torch.stack([x.expand_as(z), y + lift.expand_as(z), z], -1)[..., None, :]

        def gap(m):
            m = m.unflatten(-1, (3, 3, 3))
            pos = m[:, :, 1:, 0].clone()
            pos[..., 2] = pos[..., 2] - m[:, :, :1, 0, 2]
            d = torch.nn.functional.normalize(m[:, :, 1:, 1], dim=-1)
            rel = at - pos[:, :, None, None]
            d = d[:, :, None, None]
            s = (rel * d).sum(-1, keepdim=True).clamp(0, 1)
            return (rel - s * d).square().sum(-1).clamp_min(1e-6).sqrt()

        r, p = (halfway(real), halfway(pred)) if between else (real, pred)
        want = gap(r).clamp_max(0.35)
        loss = loss + ((want - gap(p)).clamp_min(0).square() * there[..., None]).sum((-1, -2, -3))
    return 250 * loss


def chain_loss(pred, real, cond):
    njs, height = cond[..., 126] * 20, cond[..., 127] + 1.7
    lift = ((height - 1.8) * 0.5).clamp(-0.2, 0.6)
    loss = 0
    for hand in (0, 1):
        k = NOTE_DIM + HAZARD_DIM + hand * (ARC_DIM + CHAIN_DIM) + ARC_DIM
        for j in (k, k + 4):
            close, side, x, y = cond[..., j:j + 4].unbind(-1)
            dt = -close.clamp_min(1e-9).log() / 3 * side.sign()
            near = (close > 0) & (dt.abs() < 0.13)

            def gap(m):
                m = m.unflatten(-1, (3, 3, 3))
                pos, d = m[:, :, hand + 1, 0], torch.nn.functional.normalize(m[:, :, hand + 1, 1], dim=-1)
                at = torch.stack([x, y + 1.4 + lift, m[:, :, 0, 0, 2] + NOTE_Z + dt * njs], -1)
                s = ((at - pos) * d).sum(-1, keepdim=True).clamp(0, 1)
                return (at - pos - s * d).square().sum(-1).clamp_min(1e-6).sqrt()

            player = gap(real)
            there = near * torch.maximum((1 - dt.abs() / 0.03).clamp_min(0), ((0.2 - player) / 0.1).clamp(0, 1))
            loss = loss + (gap(pred) - player.clamp_min(0.1)).clamp_min(0).square() * there
    return 120 * loss


def clear_loss(pred, real, cond):
    B, T = pred.shape[:2]
    notes = cond[..., :126].view(B, T, 2, 7, 9)
    njs, height = cond[..., 126, None, None] * 20, cond[..., 127, None, None] + 1.7
    y = pred.new_tensor(LAYER_Y)[(notes[..., 4] + 1).round().long().clamp(0, 2)] + ((height - 1.8) * 0.5).clamp(-0.2, 0.6)
    between = lambda m, f: torch.cat([m[:, :-1] + (m[:, 1:] - m[:, :-1]) * f, m[:, -1:]], 1)
    loss = 0
    for part in (0, 0.25, 0.5, 0.75):
        later = part / 60
        dt = notes[..., 0] - later

        def gap(m):
            m = (between(m, part) if part else m).unflatten(-1, (3, 3, 3))
            pos = m[:, :, 1:, 0].flip(2)[:, :, :, None]
            d = torch.nn.functional.normalize(m[:, :, 1:, 1].flip(2), dim=-1)[:, :, :, None]
            at = torch.stack([notes[..., 3], y, m[:, :, :1, 0, 2, None] + NOTE_Z + dt * njs], -1)
            s = ((at - pos) * d).sum(-1, keepdim=True).clamp(0, 1)
            return (at - pos - s * d).square().sum(-1).clamp_min(1e-6).sqrt()

        soon = notes[..., 8] * ((0.12 - dt) / 0.04).clamp(0, 1) * ((dt + 0.05) / 0.03).clamp(0, 1)
        loss = loss + ((gap(real).clamp_max(0.4) - gap(pred)).clamp_min(0).square() * soon).sum((-1, -2))
    return 50 * loss


def loss_fn(model, x1, cond):
    B = len(x1)
    t = torch.sigmoid(torch.randn(B, device=x1.device))
    noise = torch.randn_like(x1)
    x = noise + (x1 - noise) * t[:, None, None]
    known = torch.zeros(B, WIN, device=x1.device)
    known[:, :PREFIX] = (torch.rand(B, 1, device=x1.device) < 0.8).float()
    x = torch.where(known[..., None] > 0, x1 + 0.02 * torch.randn_like(x1), x)
    with torch.autocast(x1.device.type, dtype=torch.bfloat16):
        pred = model(x, known, t, cond)
    pred = pred.float()
    err = pred - x1
    e = (err * model.std).view(B, WIN, 3, 3, 3)[:, :, 1:]
    tip = (e[..., 0, :] + e[..., 1, :]).square().sum(-1).mean(-1)
    vel = (err[:, 1:] - err[:, :-1]).square().mean(-1)
    near = cond[..., :126].view(B, WIN, 14, 9)[..., 2].amax(-1)
    danger = cond[..., NOTE_DIM:NOTE_DIM + HAZARD_DIM - 1].amax(-1)
    k = NOTE_DIM + HAZARD_DIM
    curve = cond[..., [k + h * (ARC_DIM + CHAIN_DIM) + j for h in (0, 1) for j in (ARC_DIM, ARC_DIM + 4)]].amax(-1)
    w = (1 - known) * (0.5 + 2 * torch.maximum(torch.maximum(near, danger), curve) ** 2)
    w[:, PREFIX - 8:PREFIX] += known[:, :1]
    w[:, PREFIX:PREFIX + 4] += 2 * known[:, :1]
    steady = 1 - known[:, 1:]
    steady[:, PREFIX - 8:PREFIX - 1] = 1
    moved, real = pred * model.std + model.mean, x1 * model.std + model.mean
    total = (err.square().mean(-1) + 4 * tip) * w
    total = total + (dodge_loss(moved, real, cond) + bomb_loss(moved, real, cond) + chain_loss(moved, real, cond)
                     + clear_loss(moved, real, cond)) * w
    total[:, 1:] += 4 * vel * steady
    weight = 1 / (1 - t).clamp_min(0.2)
    return (total.sum(1) / w.sum(1) * weight).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--data", default="data/replays")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=2000)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not any(Path(args.data).glob("*.npz")):
        raise SystemExit(f"no replays in {args.data}; run python -m downloader first")
    if dev == "cpu":
        print("no NVIDIA GPU found (or PyTorch was installed without CUDA); training on the CPU is far too slow")
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "latest.pt"

    model = FlowModel().to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    data = iter(DataLoader(Stream(args.data, args.batch), batch_size=None, num_workers=args.workers,
                           prefetch_factor=4 if args.workers else None, pin_memory=dev == "cuda"))
    step = 0
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(s["model"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        print(f"resumed at step {step}")
    else:
        sample = torch.cat([next(data)[0] for _ in range(20)]).flatten(0, 1)
        for m in (model, ema):
            m.mean.copy_(sample.mean(0))
            m.std.copy_(sample.std(0).clamp_min(0.05))
    print(f"{count(model) / 1e6:.2f}M parameters on {dev}", flush=True)
    def save():
        tmp = out / "latest.tmp"
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step), tmp)
        for _ in range(60):
            try:
                os.replace(tmp, ckpt)
                return
            except PermissionError:
                time.sleep(1)
        print(f"could not replace {ckpt}; newest save is {tmp}", flush=True)

    start, tick, run = time.time(), time.time(), 0.0
    try:
        while (done := (time.time() - start) / (args.hours * 3600)) < 1:
            lr = args.lr * min(1, (step + 1) / 1000) * min(1, 0.05 + (1 - done) / 0.3)
            for g in opt.param_groups:
                g["lr"] = lr
            x, c = (b.to(dev, non_blocking=True) for b in next(data))
            loss = loss_fn(model, (x - model.mean) / model.std, c)
            if not torch.isfinite(loss):
                print(f"step {step}: loss is {loss.item()}, skipped", flush=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(EMA, (step + 1) / (step + 10)))
            run += loss.detach()
            if step % 200 == 0:
                print(f"step {step:6d} | loss {float(run) / 200:.4f} | {200 / (time.time() - tick):.1f} it/s | "
                      f"{(time.time() - start) / 60:.0f} min", flush=True)
                tick, run = time.time(), 0.0
            if step % args.save_every == 0:
                save()
    except KeyboardInterrupt:
        pass
    save()
    print(f"saved {ckpt} at step {step}")


if __name__ == "__main__":
    main()
