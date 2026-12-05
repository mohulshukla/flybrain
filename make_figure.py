"""Final comparison figure for the video: clips/figure_models.png (1920x1080).
Data: walk_baselines_runs.jsonl (real FlyWire wiring, lockstep, seeds in the file)."""
import json, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [json.loads(l) for l in open("walk_baselines_runs.jsonl") if '"FlyWire' in l and '"lockstep"' in l]
L = collections.defaultdict(dict)                      # learner -> seed -> record
for r in rows:
    for k, v in r["learner"].items():
        L[k][r["seed"]] = v
order = ["fly", "cut", "mlp", "lineartd"]
names = {"fly": "Fly brain", "cut": "Fly brain,\nfeedback loop cut", "mlp": "Neural network\n(online TD)", "lineartd": "Linear TD"}
n = len(L["fly"])
BG, INK, GREY = "#EEE8DC", "#22201c", "#8a857a"
col = {"fly": "#1f6f5c", "cut": "#b8b2a4", "mlp": "#9a6a2a", "lineartd": "#5b6f9a"}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 20, "axes.edgecolor": INK, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
fig.text(0.05, 0.92, "Same rooms, same food, same tests. Only the fly circuit values what food is found in.", fontsize=30, weight="medium")
fig.text(0.05, 0.875, f"Real FlyWire v783 wiring, {n} runs each. Fruit gives reward when eaten. Bowls and mats never do.", fontsize=20, color=GREY)

tests = [("headline", "Bowl with an orange"), ("orange_vs_cup", "Orange"), ("bowl_vs_cup", "Empty bowl"), ("mat_vs_cup", "Mat")]
ax = fig.add_axes([0.05, 0.19, 0.50, 0.59], facecolor=BG)
w = 0.2
for i, k in enumerate(order):
    y = [sum(L[k][s]["tests"].get(t) == "target" for s in L[k]) for t, _ in tests]
    x = np.arange(len(tests)) + (i - 1.5) * w
    ax.bar(x, y, w * 0.9, color=col[k], label=names[k].replace("\n", " "))
    for xi, yi in zip(x, y):
        ax.text(xi, yi + 0.05, str(yi), ha="center", va="bottom", fontsize=17, color=INK)
ax.set_xticks(np.arange(len(tests))); ax.set_xticklabels([t[1] for t in tests], fontsize=21)
ax.set_yticks(range(n + 1)); ax.set_ylim(0, n + 0.45); ax.set_ylabel(f"runs where it walked to it (of {n})")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.axvspan(1.5, 3.5, color="#e3dccd", zorder=0)
ax.text(0.5, n + 0.28, "food it has eaten", ha="center", fontsize=18, color=GREY)
ax.text(2.5, n + 0.28, "never rewarded", ha="center", fontsize=18, color=INK, weight="medium")
ax.legend(frameon=False, fontsize=17, loc="upper left", bbox_to_anchor=(-0.01, -0.1), ncol=4, columnspacing=1.2, handlelength=1.2)
ax.set_title("Test in a new room, learning off: does it walk to it rather than a cup?", loc="left", fontsize=22, pad=34)

ax2 = fig.add_axes([0.63, 0.19, 0.33, 0.59], facecolor=BG)
objs = [("bowl", "Bowl"), ("mat", "Mat")]
for i, k in enumerate(order):
    y = [np.mean([L[k][s]["v"][o] for s in L[k]]) for o, _ in objs]
    x = np.arange(len(objs)) + (i - 1.5) * w
    ax2.bar(x, y, w * 0.9, color=col[k])
    for xi, yi in zip(x, y):
        ax2.text(xi, max(yi, 0) + 0.003, f"{yi:.2f}", ha="center", va="bottom", fontsize=16)
ax2.axhline(0, color=INK, lw=1); ax2.set_ylim(0, 0.095)
ax2.set_xticks(np.arange(len(objs))); ax2.set_xticklabels([o[1] for o in objs], fontsize=21)
ax2.set_ylabel("learned value at the end (reward = 1)")
for s in ("top", "right"): ax2.spines[s].set_visible(False)
ax2.set_title("Value given to things that never paid", loc="left", fontsize=22, pad=34)
fig.text(0.05, 0.025, "Baselines learn from the same views and rewards as the fly brain, then walk the tests on their own.  Source: walk_baselines_results.md", fontsize=15, color=GREY)
fig.savefig("clips/figure_models.png", facecolor=BG)
print("ok", {k: {t: sum(L[k][s]['tests'].get(t) == 'target' for s in L[k]) for t, _ in tests} for k in order})
