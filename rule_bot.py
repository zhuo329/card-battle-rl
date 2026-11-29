# -*- coding: utf-8 -*-
"""
傻瓜对手（规则 bot）
========================================
这是你要打败的标尺，也是「参照物」。

它不聪明，只会四条：
  1. 能一刀砍死就先砍死
  2. 快被打死了（这回合挡不住就要死）就补格挡
  3. 血还多、力量没叠满，就先打强化
  4. 其余情况打伤害最高的牌，实在没牌可出就结束回合

注意：它和前 3 关的 AI 用的不是一套东西——它是人写死的规则，
而你要训练的是"自己学出来的 AI"。
"""

from __future__ import annotations

from card_env import CARD_DEFS, CARD_ORDER, CardBattleEnv


def _attack_value(env: CardBattleEnv, card: str) -> int:
    """这张牌当前能打出的总伤害，含力量加成与「对攻击意图额外加伤」的效果。"""
    d = CARD_DEFS[card]
    if d["kind"] != "attack":
        return 0
    bonus = 0
    if getattr(env, "charge_bonus", 0) and card == "charge" and env.intent["kind"] == "attack":
        bonus = env.charge_bonus
    return (d["dmg"] + env.player_strength + bonus) * d.get("times", 1)


def _incoming_damage(env: CardBattleEnv) -> int:
    """敌人下回合要打多少（只看当前意图，这也正是意图系统的意义）。"""
    if env.intent["kind"] != "attack":
        return 0
    return env.intent["value"] + env.enemy_strength


def rule_policy(env: CardBattleEnv) -> int:
    mask = env.action_masks()
    playable = [c for c, ok in zip(CARD_ORDER, mask) if ok]

    # 1) 斩杀：只有不带穿甲的牌能靠格挡数值判断，这里一律按"打完能致死"处理
    for c in playable:
        if CARD_DEFS[c]["kind"] == "attack":
            if _attack_value(env, c) >= env.enemy_hp + env.enemy_block:
                return CARD_ORDER.index(c)

    incoming = _incoming_damage(env)
    unblocked = max(0, incoming - env.player_block)
    danger = unblocked >= env.player_hp - 2

    # 2) 濒死先保命
    if danger:
        guards = [c for c in playable if CARD_DEFS[c]["kind"] == "skill"]
        if guards:
            best = max(guards, key=lambda c: CARD_DEFS[c]["block"])
            return CARD_ORDER.index(best)

    # 3) 顺风先叠力量（最多叠到 6）
    if "strengthen" in playable and env.player_strength < 6 and env.player_hp > 25:
        return CARD_ORDER.index("strengthen")

    # 4) 有威胁就补一点格挡
    if unblocked > 0 and env.player_hp < 35:
        guards = [c for c in playable if CARD_DEFS[c]["kind"] == "skill"]
        if guards:
            best = max(guards, key=lambda c: CARD_DEFS[c]["block"])
            return CARD_ORDER.index(best)

    # 5) 打最高的伤害
    attacks = [c for c in playable if CARD_DEFS[c]["kind"] == "attack"]
    if attacks:
        best = max(attacks, key=lambda c: _attack_value(env, c))
        return CARD_ORDER.index(best)

    return CardBattleEnv.END_TURN


if __name__ == "__main__":
    import argparse
    from card_env import DIFFICULTIES, play_episode

    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--games", type=int, default=300)
    args = ap.parse_args()

    from card_env import resolve_difficulty
    cfg = DIFFICULTIES[resolve_difficulty(args.difficulty)]
    wins, stages, turns = 0, [], []
    for i in range(args.games):
        env = CardBattleEnv(reward_mode="v1", seed=i, **cfg)
        result, stage, turn = play_episode(env, rule_policy)
        wins += result == "win"
        stages.append(stage)
        turns.append(turn)
    print(f"规则 bot 通关率 {wins / args.games:.1%} | "
          f"平均止步第 {sum(stages) / args.games:.2f} 关 | 平均 {sum(turns) / args.games:.1f} 步")
