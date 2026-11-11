#!/usr/bin/env python3
"""Offline top-down preview of the Extreme Parkour terrain — no Isaac Sim required.

Builds the heightfield exactly like the sim does (pure numpy) and saves a PNG so you
can see every terrain type and its goals with your own eyes. Useful to confirm the
terrain before launching the full simulator.

    python scripts/tools/preview_terrain.py                 # per-type tiles at hard difficulty
    python scripts/tools/preview_terrain.py --difficulty 0.4
    python scripts/tools/preview_terrain.py --full          # one big top-down of the whole grid
"""
import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --- stub the few isaaclab imports the terrain module needs, so we can build offline ---
def _configclass(cls):
    def __init__(self, **kw):
        for k in list(vars(cls)):
            if not k.startswith("__") and not callable(getattr(cls, k)):
                setattr(self, k, getattr(cls, k))
        for k, v in kw.items():
            setattr(self, k, v)
    cls.__init__ = __init__
    cls.copy = lambda s: s
    cls.validate = lambda s: []
    return cls


for _m in ["isaaclab.sim", "isaaclab.terrains.terrain_importer", "isaaclab.utils",
           "isaaclab", "isaaclab.terrains"]:
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["isaaclab.sim"].SimulationContext = object
sys.modules["isaaclab.terrains.terrain_importer"].TerrainImporter = object
sys.modules["isaaclab.utils"].configclass = _configclass

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(_HERE, "..", "..", "source", "B2_Lab", "B2_Lab", "terrains", "extreme_parkour_terrain.py")
_spec = importlib.util.spec_from_file_location("ep_terrain", _MOD)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", type=float, default=1.0, help="0..1 difficulty for the per-type view")
    ap.add_argument("--full", action="store_true", help="render the whole curriculum grid instead of per-type tiles")
    ap.add_argument("--out", default=os.path.join(_HERE, "terrain_preview.png"))
    args = ap.parse_args()

    cfg = ep.ExtremeParkourTerrainCfg()
    names = [t[0] for t in cfg.terrain_types]
    hs, vs = cfg.horizontal_scale, cfg.vertical_scale
    s = getattr(cfg, "scale", 1.0)                       # uniform world scale-up
    hs, vs = hs * s, vs * s
    lx, wy = cfg.terrain_length * s, cfg.terrain_width * s

    if args.full:
        B = ep._ExtremeParkourTerrainBuilder(cfg)
        hf = B.height_field_raw.astype(float) * vs
        x0, y0 = -cfg.border_size * s, -cfg.border_size * s
        x1 = hf.shape[0] * hs + x0
        y1 = hf.shape[1] * hs + y0
        fig, axp = plt.subplots(figsize=(min(0.02 * hf.shape[0], 30), min(0.02 * hf.shape[1], 30)))
        im = axp.imshow(hf.T, origin="lower", extent=[x0, x1, y0, y1], cmap="terrain", aspect="equal")
        for i in range(cfg.num_rows):
            for j in range(cfg.num_cols):
                g = B.goals[i, j]
                axp.scatter(g[:, 0], g[:, 1], s=4, c="red")
        axp.set_title("Extreme Parkour terrain — full curriculum (rows=difficulty, cols=type)")
        axp.set_xlabel("x [m] forward"); axp.set_ylabel("y [m] lateral")
        fig.colorbar(im, ax=axp, label="height [m]", shrink=0.5)
        fig.tight_layout(); fig.savefig(args.out, dpi=130)
        print(f"wrote {args.out}  ({hf.shape[0]}x{hf.shape[1]} px grid)")
        return

    # per-type tiles at the requested difficulty — build one representative tile per type
    B = ep._ExtremeParkourTerrainBuilder(ep.ExtremeParkourTerrainCfg(num_rows=2, num_cols=cfg.num_cols))
    prop = B.proportions                    # cumulative type weights, len == #types
    names = B._type_names

    ncol = 2
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.2 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for t, name in enumerate(names):
        ax = axes[t]
        lo = 0.0 if t == 0 else prop[t - 1]
        choice = 0.5 * (lo + prop[t])       # a choice that lands in this type's band
        sub = B._make_terrain(choice, args.difficulty)
        tile = sub.height_field_raw.astype(float) * vs      # (x_px, y_px); vs already *scale
        im = ax.imshow(tile.T, origin="lower", extent=[0, lx, 0, wy], cmap="terrain", aspect="auto")
        g = sub.goals * s                   # tile-local meters, scaled
        ax.plot(g[:, 0], g[:, 1], "-o", c="red", ms=3, lw=0.8)
        ax.scatter([1.0 * s], [wy / 2], c="black", marker="s", s=18)
        ax.set_title(f"{name}  (z {tile.min():.2f}..{tile.max():.2f} m)", fontsize=9)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        fig.colorbar(im, ax=ax, shrink=0.8)
    for k in range(len(names), len(axes)):
        axes[k].axis("off")
    fig.suptitle(f"Extreme Parkour terrain tiles @ difficulty={args.difficulty:.2f}  "
                 f"(red=goals zig-zag, black=spawn)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
