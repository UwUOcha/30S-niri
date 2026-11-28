#!/usr/bin/env python3
"""Summarizes $XDG_RUNTIME_DIR/niri-frame-timing.csv written by `debug { log-frame-timing }`.

Usage: frame-timing-report.py [csv] [--last SECONDS]
"""
import collections
import os
import statistics
import sys

args = sys.argv[1:]
last = None
if "--last" in args:
    i = args.index("--last")
    last = float(args[i + 1]) * 1000
    del args[i:i + 2]
path = args[0] if args else os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "niri-frame-timing.csv")

renders, presents = {}, {}
for line in open(path):
    if line.startswith("#"):
        continue
    f = line.rstrip("\n").split(",")
    if f[0] == "R" and len(f) == 8:
        _, out, target, start, queued, gpu, kind, dmg = f
        renders[(out, target)] = (float(start), float(queued), float(gpu) if gpu else None, kind, int(dmg))
    elif f[0] == "P" and len(f) == 5:
        _, out, target, presented, handled = f
        presents[(out, target)] = (float(presented), float(handled))

if last is not None and renders:
    newest = max(float(t) for _, t in renders)
    renders = {k: v for k, v in renders.items() if float(k[1]) >= newest - last}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def fmt(xs):
    if not xs:
        return "-"
    return f"p50 {pct(xs, 50):6.2f}  p90 {pct(xs, 90):6.2f}  p99 {pct(xs, 99):6.2f}  max {max(xs):6.2f}"


by_out = collections.defaultdict(list)
for (out, target), r in renders.items():
    p = presents.get((out, target))
    if p:
        by_out[out].append((float(target), r, p))

for out, frames in sorted(by_out.items()):
    frames.sort()
    targets = [t for t, _, _ in frames]
    steps = [b - a for a, b in zip(targets, targets[1:])]
    refresh = pct(steps, 10) if steps else 4.1667
    print(f"=== {out}: {len(frames)} frames, refresh ~{refresh:.2f} ms")
    for kind in ("cursor", "render", "scanout"):
        sel = [(t, r, p) for t, r, p in frames if r[3] == kind]
        if not sel:
            continue
        late = [(t, r, p) for t, r, p in sel if p[0] > refresh / 2]
        print(f"  {kind:7s}: {len(sel):6d} frames, presented late: {len(late)} ({100 * len(late) / len(sel):.1f}%)")
        print(f"    start  (vs target)      {fmt([r[0] for _, r, _ in sel])}")
        print(f"    cpu    (queued-start)   {fmt([r[1] - r[0] for _, r, _ in sel])}")
        gpu = [(r[2] - r[1]) for _, r, _ in sel if r[2] is not None]
        if gpu:
            print(f"    gpu    (done-queued)    {fmt(gpu)}")
            print(f"    gpu_done (vs target)    {fmt([r[2] for _, r, _ in sel if r[2] is not None])}")
        if late:
            print("    late frames: start / queued / gpu_done / presented (ms vs target), damage px")
            for t, r, p in late[:15]:
                g = f"{r[2]:6.2f}" if r[2] is not None else "     -"
                print(f"      {r[0]:6.2f} / {r[1]:6.2f} / {g} / {p[0]:6.2f}   {r[4]}")
        if kind == "render":
            ok = [r[4] for _, r, p in sel if p[0] <= refresh / 2]
            bad = [r[4] for _, r, p in late]
            if ok and bad:
                print(f"    damage px: on-time median {statistics.median(ok):.0f}, late median {statistics.median(bad):.0f}")
