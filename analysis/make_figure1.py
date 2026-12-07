import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sc = pd.read_csv("../outputs/scored.csv")
u = sc[sc.usable & sc.verified]
rows = [("C0_clean", "Correct color"), ("CW_color_withheld", "Color withheld"), ("XV_color_wrong", "Wrong color"),
        ("XV_instr", "Wrong color + instruction"), ("XV_json", "Wrong color, JSON format")]
models = [("smolvlm-500m", "SmolVLM-500M"), ("qwen2vl-2b", "Qwen2-VL-2B")]
cats = [("wrong_only", "Wrong color only", "#C8650A", None), ("both", "Both colors", "#6D5BD0", "////"),
        ("true_only", "True color only", "#0E9384", None), ("neither", "No color named", "#D3D8DF", None)]
out = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
for ax, (mk, mname) in zip(axes, models):
    for i, (cond, lab) in enumerate(rows):
        g = u[(u.model == mk) & (u.condition == cond)]
        t, w = g.true_color, g.wrong_color
        vals = {"wrong_only": (w & ~t).mean(), "both": (w & t).mean(), "true_only": (t & ~w).mean(), "neither": (~t & ~w).mean()}
        out[f"{mk}|{cond}"] = {k: round(float(v) * 100, 1) for k, v in vals.items()} | {"n": int(len(g))}
        left = 0
        y = len(rows) - 1 - i
        for key, _, color, hatch in cats:
            v = vals[key] * 100
            ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, hatch=hatch)
            if v >= 7:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="#1F2933" if key == "neither" else "white", fontweight="bold")
            left += v
    ax.set_xlim(0, 100); ax.set_title(mname, fontsize=10, loc="left", fontweight="bold")
    ax.set_xlabel("Share of usable descriptions (%)")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows][::-1])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.xaxis.grid(True, color="#E5E7EB", linewidth=0.6); ax.set_axisbelow(True)
handles = [Patch(facecolor=c, edgecolor="white", hatch=h, label=l) for _, l, c, h in cats]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("figure1.png", dpi=300); fig.savefig("Figure_1.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
json.dump(out, open("fig1_data.json", "w"), indent=1); print(json.dumps(out)[:900])
