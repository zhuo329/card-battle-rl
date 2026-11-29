# -*- coding: utf-8 -*-
"""
出图脚本：把实验结果画成两张能给 HR / 面试官看的图
========================================
1) figs/01_learning_curve.png  真实学习曲线（按检查点逐个评估，不是手工画的）
2) figs/02_ab_card_usage.png   A/B 两组 8 张卡的使用率对比
3) figs/03_difficulty.png      三档难度下三种打法的通关率

用法：
    python figures.py                # 曲线已有缓存就直接画图
    python figures.py --recalc       # 重新评估所有检查点（约 2-3 分钟）

依赖：matplotlib（pip install matplotlib）
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from card_env import DIFFICULTIES, GymCardBattle
from evaluate import run_episode

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figs"
CSV_PATH = ROOT / "results" / "learning_curve.csv"

# 统一风格：白底、细网格、少颜色
INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#e5484d"
BLUE = "#3a6ea5"
GRID = "#e4e7eb"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

RULE_BOT_WIN = 0.406          # 12 张卡组、困难档、1000 局
FINAL_WIN = 0.964             # B 组最终胜率


def eval_checkpoints(episodes: int = 300, charge_bonus: int = 5) -> list[tuple[int, float]]:
    """逐个检查点评测，返回 [(训练步数, 通关率), ...]"""
    from sb3_contrib import MaskablePPO

    cfg = DIFFICULTIES["困难"]
    env = GymCardBattle(max_turns=200, deck_mode="all", charge_bonus=charge_bonus, **cfg)

    ckpts = []
    for p in (ROOT / "models" / "all_charge_fix").glob("ckpt_*.zip"):
        m = re.search(r"_(\d+)_steps", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    ckpts.sort()

    rows = []
    for steps, path in ckpts:
        model = MaskablePPO.load(path)
        rng = random.Random(2026)
        wins = 0
        for _ in range(episodes):
            result, *_ = run_episode(env, "model", model, rng)
            wins += 1 if result == "win" else 0
        rate = wins / episodes
        rows.append((steps, rate))
        print(f"{steps:>7,} 步   通关率 {rate:6.1%}")

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["steps", "win_rate", "episodes"])
        w.writerows([(s, r, episodes) for s, r in rows])
    return rows


def load_curve() -> tuple[list[tuple[int, float]], int]:
    with CSV_PATH.open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    rows = [(int(r["steps"]), float(r["win_rate"])) for r in records]
    episodes = int(records[0]["episodes"]) if records and "episodes" in records[0] else 300
    return rows, episodes


def fig_learning_curve(rows: list[tuple[int, float]], episodes: int) -> None:
    xs = [s / 10000 for s, _ in rows]
    ys = [r * 100 for _, r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    ax.plot(xs, ys, color=ACCENT, lw=2.4, marker="o", ms=5,
            markerfacecolor="white", markeredgewidth=1.8, zorder=3,
            label="AI（PPO）通关率")

    ax.axhline(RULE_BOT_WIN * 100, color=MUTED, ls="--", lw=1.4, zorder=2)
    ax.annotate(f"规则 Bot 基线 {RULE_BOT_WIN:.1%}", xy=(xs[0], RULE_BOT_WIN * 100),
                xytext=(0, -14), textcoords="offset points", color=MUTED, fontsize=10)

    ax.scatter([xs[-1]], [ys[-1]], s=70, color=ACCENT, zorder=4)
    ax.annotate(f"{ys[-1]:.1f}%", xy=(xs[-1], ys[-1]), xytext=(-6, 10),
                textcoords="offset points", color=ACCENT, fontsize=12,
                fontweight="bold", ha="right")

    ax.set_xlabel("训练步数（万步）")
    ax.set_ylabel("通关率")
    ax.set_ylim(30, 105)
    ax.set_xlim(0, max(xs) + 1.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title(f"困难档 · 12 张卡组 · 每个检查点评估 {episodes} 局", fontsize=13, pad=14, loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "01_learning_curve.png")
    plt.close(fig)


def fig_card_usage() -> None:
    cards = ["挥砍", "重击", "防御", "铁壁", "强化", "连击", "破甲", "蓄力斩"]
    a = [13.5, 15.1, 7.8, 8.0, 13.2, 11.1, 1.6, 1.5]
    b = [13.9, 11.2, 11.0, 8.7, 11.0, 10.0, 1.7, 4.4]

    x = range(len(cards))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ax.bar([i - w / 2 for i in x], a, w, color="#c9d6e4", label="A 组：蓄力斩 2 费 10 伤")
    ax.bar([i + w / 2 for i in x], b, w, color=BLUE, label="B 组：蓄力斩绑定意图 +5")

    ax.annotate("1.5% → 4.4%", xy=(7, 4.4), xytext=(0, 12), textcoords="offset points",
                ha="center", color=ACCENT, fontsize=10, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(cards)
    ax.set_ylabel("出牌占比")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title("8 张卡的使用率：改一张卡，废弃牌被重新启用", fontsize=13, pad=14, loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "02_ab_card_usage.png")
    plt.close(fig)


def fig_difficulty() -> None:
    tiers = ["简单", "中等", "困难"]
    random_ = [21.3, 0.0, 0.0]
    greedy = [100.0, 44.0, 0.0]
    rule = [100.0, 99.3, 59.0]

    x = range(len(tiers))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
    ax.bar([i - w for i in x], random_, w, color="#e4e7eb", label="随机乱打")
    ax.bar(list(x), greedy, w, color="#9fb3c8", label="贪心（有攻击就出）")
    ax.bar([i + w for i in x], rule, w, color=BLUE, label="规则 Bot")

    for i, v in enumerate(rule):
        ax.annotate(f"{v:.0f}%", xy=(i + w, v), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9, color=BLUE, fontweight="bold")
    # 0% 的柱子看不见，标个数字说明它确实是 0
    for i, trio in enumerate(zip(random_, greedy, rule)):
        for off, v in zip((-w, 0), trio[:2]):
            if v == 0:
                ax.annotate("0%", xy=(i + off, 1.5), ha="center", fontsize=8.5, color=MUTED)

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{t}档" for t in tiers])
    ax.set_ylabel("通关率")
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title("难度不是凑数：简单档连随机乱打都能过，困难档规则 Bot 只剩 59%",
                 fontsize=12.5, pad=34, loc="left")
    ax.legend(frameon=False, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1.4)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "03_difficulty.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recalc", action="store_true", help="重新评估所有检查点")
    ap.add_argument("--episodes", type=int, default=300)
    args = ap.parse_args()

    if args.recalc or not CSV_PATH.exists():
        rows = eval_checkpoints(args.episodes)
    else:
        rows, episodes = load_curve()
        args.episodes = episodes
        print(f"读取缓存 {CSV_PATH.relative_to(ROOT)}（加 --recalc 可重算）")

    fig_learning_curve(rows, args.episodes)
    fig_card_usage()
    fig_difficulty()
    print("\n已生成：")
    for p in sorted(FIGS.glob("*.png")):
        print(" ", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
