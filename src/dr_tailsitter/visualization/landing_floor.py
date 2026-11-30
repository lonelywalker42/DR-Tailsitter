"""Floor-constrained landing comparison figures."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

COL = {"base": "#d1495b", "floor": "#1f7a8c", "ground": "#52514e"}

def draw(times, base, floor_tab, target, output):
    """Two-panel comparison: trajectories and altitude/pitch histories."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "font.size": 7.4, "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, (ax_path, ax_hist) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14, wspace=0.26)
    for table, name, colour in ((base, "无高度约束", COL["base"]), (floor_tab, f"高度约束 H≥{target['floor']:g} m", COL["floor"])):
        ax_path.plot(table["px_m"], table["h_m"], color=colour, lw=1.5, label=name)
        index = int(np.argmin(table["h_m"]))
        ax_path.plot(table["px_m"][index], table["h_m"][index], "v", ms=5.5, color=colour,
                     mec="white", mew=0.6, zorder=8)
        ax_hist.plot(times, table["h_m"], color=colour, lw=1.4, label=name)
    ax_path.plot(*target["xy"], "X", ms=8, color="#6a4c93", mec="white", mew=0.7, label="目标落点", zorder=9)
    ax_path.axhline(0.0, color=COL["ground"], lw=0.7, ls=(0, (4, 3)))
    ax_path.set_xlabel("水平位置 x (m)")
    ax_path.set_ylabel("高度 H (m)")
    ax_path.set_title("轨迹与最低点", fontsize=8.4, loc="left")
    ax_path.legend(fontsize=6.2, loc="lower left")
    ax_hist.axhline(0.0, color=COL["ground"], lw=0.7, ls=(0, (4, 3)))
    ax_hist.set_xlabel("时间 t (s)")
    ax_hist.set_ylabel("高度 H (m)")
    ax_hist.set_title("高度历程", fontsize=8.4, loc="left")
    ax_hist.legend(fontsize=6.2, loc="upper right")
    ax_hist2 = ax_hist.twinx()
    for table, colour in ((base, COL["base"]), (floor_tab, COL["floor"])):
        ax_hist2.plot(times, np.rad2deg(table["theta_rad"]), color=colour, lw=0.9, ls="--", alpha=0.7)
    ax_hist2.set_ylabel("俯仰 θ (°，虚线)")
    fig.suptitle("着陆轨迹对比：无高度约束 vs H>0 约束", fontsize=10.5, weight="bold", y=0.96)
    fig.text(0.5, 0.905, "两种方案共用 backward 契约与 θ_end=90° 终端约束；三角标记为各自最低点",
             ha="center", fontsize=6.4, color="#52514e")
    output = Path(output)
    for suffix, kwargs in (("png", dict(dpi=300)), ("pdf", {})):
        fig.savefig(output.with_suffix("." + suffix), **kwargs)
    plt.close(fig)
    return output
