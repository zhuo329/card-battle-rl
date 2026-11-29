# -*- coding: utf-8 -*-
"""
评估脚本
========================================
同一副牌、同一套规则，跑 1000 局看谁更强。
只跑 10 局是没意义的，赢 7 局说明不了任何事。

用法：
    python evaluate.py --policy random --difficulty 困难
    python evaluate.py --policy rule   --difficulty 困难
    python evaluate.py --policy model  --model models/困难_v2/final.zip --difficulty 困难
"""

from __future__ import annotations

import argparse
import math
import random

from card_env import DIFFICULTIES, GymCardBattle, resolve_difficulty
from rule_bot import rule_policy


def wilson_ci(success: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """胜率的 95% 置信区间。样本少时区间会变宽，这就是要跑 1000 局的原因。"""
    if n == 0:
        return 0.0, 0.0
    p = success / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def run_episode(env, policy, model, rng):
    obs, _ = env.reset(seed=rng.randrange(10 ** 6))
    while True:
        if policy == "random":
            legal = [i for i, ok in enumerate(env.action_masks()) if ok]
            action = rng.choice(legal)
        elif policy == "rule":
            action = rule_policy(env.core)
        else:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return env.core.result or "truncated", info["stage"], env.core.turn_count, env.core.player_hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="rule", choices=["random", "rule", "model"])
    ap.add_argument("--model", default=None, help="--policy model 时必填")
    ap.add_argument("--difficulty", default="困难",
                    help="简单/中等/困难，或 easy/medium/hard")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--max-turns", type=int, default=200,
                    help="回合上限，用来测试策略是否依赖拖时间")
    ap.add_argument("--deck-mode", default="all", choices=["start", "all", "draft"])
    ap.add_argument("--charge-bonus", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    difficulty = resolve_difficulty(args.difficulty)

    model = None
    if args.policy == "model":
        if not args.model:
            raise SystemExit("使用 --policy model 时必须给 --model 路径")
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model)

    cfg = DIFFICULTIES[difficulty]
    env = GymCardBattle(max_turns=args.max_turns, deck_mode=args.deck_mode,
                        charge_bonus=args.charge_bonus, **cfg)
    rng = random.Random(args.seed)

    wins = 0
    stages, turns, hps = [], [], []
    for _ in range(args.episodes):
        result, stage, turn, hp = run_episode(env, args.policy, model, rng)
        wins += 1 if result == "win" else 0
        stages.append(stage)
        turns.append(turn)
        hps.append(hp)

    lo, hi = wilson_ci(wins, args.episodes)
    print(f"难度 {difficulty} | 策略 {args.policy} | {args.episodes} 局")
    print("-" * 56)
    print(f"通关率        {wins / args.episodes:6.1%}   (95% 置信区间 {lo:.1%} ~ {hi:.1%})")
    print(f"平均止步关数  {sum(stages) / args.episodes:6.2f} / 4")
    print(f"平均回合数    {sum(turns) / args.episodes:6.1f}")
    print(f"平均剩余血量  {sum(hps) / args.episodes:6.1f} / 60")


if __name__ == "__main__":
    main()
