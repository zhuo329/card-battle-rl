# -*- coding: utf-8 -*-
"""
行为分析：AI 到底是怎么赢的
========================================
光看胜率会被骗。这个脚本统计 AI 的出牌分布和最终的属性，
用来判断它学的是"正经打法"还是"钻空子"。

用法：
    python analyze.py --model models/hard_300k/final.zip --difficulty hard --episodes 200
"""

from __future__ import annotations

import argparse
import collections

from card_env import CARD_ORDER, GymCardBattle, resolve_difficulty, DIFFICULTIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--deck-mode", default="all", choices=["start", "all", "draft"])
    ap.add_argument("--charge-bonus", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO

    difficulty = resolve_difficulty(args.difficulty)
    model = MaskablePPO.load(args.model)
    env = GymCardBattle(deck_mode=args.deck_mode, charge_bonus=args.charge_bonus,
                        **DIFFICULTIES[difficulty])

    counter = collections.Counter()
    wins = 0
    turns, strengths, hp_left = [], [], []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed * 1000 + ep)
        while True:
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            action = int(action)
            counter[CARD_ORDER[action] if action < len(CARD_ORDER) else "结束回合"] += 1
            obs, _, term, trunc, _ = env.step(action)
            if term or trunc:
                break
        wins += 1 if env.core.result == "win" else 0
        turns.append(env.core.turn_count)
        strengths.append(env.core.player_strength)
        hp_left.append(env.core.player_hp)

    total = sum(counter.values())
    print(f"难度 {difficulty} | {args.episodes} 局 | 通关率 {wins / args.episodes:.1%}")
    print(f"平均回合 {sum(turns) / args.episodes:.1f} | 平均剩余血量 {sum(hp_left) / args.episodes:.1f}"
          f" | 平均力量 {sum(strengths) / args.episodes:.1f}")
    print("-" * 50)
    print("出牌分布：")
    for name, cnt in counter.most_common():
        print(f"  {name:<8}{cnt:>7} 次  ({cnt / total:.1%})")


if __name__ == "__main__":
    main()
