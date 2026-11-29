# -*- coding: utf-8 -*-
"""
《卡牌对决》强化学习环境
========================================
只用 Python 标准库，不装任何东西就能跑：

    python card_env.py --selftest

它会分别用「随机乱打」和「傻瓜对手」跑若干局，打印每关的胜负，
用来确认这份代码的规则和你那个网页游戏一致。

要改数值，只改下面「第 1 节 数值表」。
要加新卡，在 CARD_DEFS 里加一行，并把动作数从 9 改成 10。
"""

from __future__ import annotations

import argparse
import random

# ============================================================
# 第 1 节 · 数值表（改这里 = 改游戏平衡）
# ============================================================

CARD_DEFS = {
    # key       费用  类型      伤害  段数  穿甲  格挡  力量
    "strike":     dict(cost=1, kind="attack", dmg=6,  times=1, pierce=False),
    "heavy":      dict(cost=2, kind="attack", dmg=14, times=1, pierce=False),
    "defend":     dict(cost=1, kind="skill",  block=5),
    "fortress":   dict(cost=2, kind="skill",  block=11),
    "strengthen": dict(cost=1, kind="power",  strength=2),
    "pierce":     dict(cost=1, kind="attack", dmg=4,  times=1, pierce=True),
    "combo":      dict(cost=1, kind="attack", dmg=3,  times=2, pierce=False),
    "charge":     dict(cost=2, kind="attack", dmg=10, times=1, pierce=False),
}

# 动作 0~7 依次对应上面这 8 张牌，动作 8 是「结束回合」
CARD_ORDER = list(CARD_DEFS.keys())

START_DECK = ["strike"] * 4 + ["heavy"] * 2 + ["defend"] * 3 + ["fortress"]

# 全卡池起手：8 种牌都在牌库里，用来测「每张牌到底有没有人用」
START_DECK_ALL = (["strike"] * 3 + ["heavy"] * 2 + ["defend"] * 2 + ["fortress"]
                  + ["strengthen", "pierce", "combo", "charge"])

# 战后奖励卡池（和网页游戏一致）
REWARD_POOL = ["strike", "heavy", "defend", "fortress", "strengthen", "pierce", "combo", "charge"]

# 敌人：前三关是随机出手（weight 是权重），Boss 是固定循环（pattern）
ENEMIES = [
    dict(name="史莱姆", hp=24, moves=[
        dict(kind="attack", value=5,  weight=60),
        dict(kind="attack", value=9,  weight=40),
    ]),
    dict(name="哥布林", hp=32, moves=[
        dict(kind="attack", value=7,  weight=50),
        dict(kind="block",  value=6,  weight=25),
        dict(kind="attack", value=11, weight=25),
    ]),
    dict(name="骷髅", hp=40, moves=[
        dict(kind="attack", value=9,  weight=45),
        dict(kind="buff",   value=4,  weight=25),
        dict(kind="block",  value=8,  weight=30),
    ]),
    dict(name="暗影魔王", hp=65, pattern=[
        dict(kind="attack", value=7),
        dict(kind="block",  value=10),
        dict(kind="attack", value=15),
    ]),
]

PLAYER_MAX_HP = 60
ENERGY_PER_TURN = 3
DRAW_PER_TURN = 5
HEAL_AFTER_WIN = 10

# 三档难度（我加的挑战模式，原版游戏只有「简单」这一档的数值）
# 实测基准：简单档贪心打法就能 100% 通关，所以必须往上加才有训练空间
DIFFICULTIES = {
    "简单": dict(enemy_hp_mult=1.0, enemy_dmg_mult=1.0),
    "中等": dict(enemy_hp_mult=1.7, enemy_dmg_mult=1.0),
    "困难": dict(enemy_hp_mult=2.0, enemy_dmg_mult=1.2),
}

# 命令行里用英文别名更省事（中文参数在某些终端会乱码）
DIFFICULTY_ALIASES = {"easy": "简单", "medium": "中等", "hard": "困难"}


def resolve_difficulty(name: str) -> str:
    """接受 简单/中等/困难 或 easy/medium/hard，统一返回中文键。"""
    name = DIFFICULTY_ALIASES.get(name.strip().lower(), name.strip())
    if name not in DIFFICULTIES:
        raise SystemExit(f"未知难度：{name}，可选 {'/'.join(DIFFICULTIES)} 或 easy/medium/hard")
    return name


# ============================================================
# 第 2 节 · 观测（给 AI 看的 25 个数字）
# ============================================================
# 顺序千万别随便改，改了就要同步改下面 _obs() 里的实现。
OBS_LAYOUT = [
    (0,  "我的血量 / 60"),
    (1,  "我的格挡 / 20"),
    (2,  "我的力量 / 10"),
    (3,  "我的剩余能量 / 3"),
    (4,  "敌人血量占其上限的比例"),
    (5,  "敌人格挡 / 15"),
    (6,  "敌人力量 / 10"),
    (7,  "敌人意图是不是攻击（0 或 1）"),
    (8,  "敌人意图是不是格挡（0 或 1）"),
    (9,  "敌人意图是不是加力量（0 或 1）"),
    (10, "敌人这次意图的数值 / 20"),
    (11, "当前关卡 / 4"),
    (12, "抽牌堆还剩几张 / 20"),
    (13, "弃牌堆有几张 / 20"),
    (14, "手上有几张挥砍 / 3"),
    (15, "手上有几张重击 / 3"),
    (16, "手上有几张防御 / 3"),
    (17, "手上有几张铁壁 / 3"),
    (18, "手上有几张强化 / 3"),
    (19, "手上有几张破甲 / 3"),
    (20, "手上有几张连击 / 3"),
    (21, "手上有几张蓄力斩 / 3"),
    (22, "手牌总数 / 10"),
    (23, "卡组总张数 / 20"),
    (24, "打到第几回合 / 30"),
]
OBS_DIM = len(OBS_LAYOUT)


class CardBattleEnv:
    """一个不依赖 gym 的环境骨架，接口照着 gym 写，方便后面套壳。"""

    NUM_ACTIONS = len(CARD_ORDER) + 1   # 8 张牌 + 结束回合
    END_TURN = len(CARD_ORDER)

    def __init__(self, reward_mode: str = "v2", max_turns: int = 200, seed: int | None = None,
                 enemy_hp_mult: float = 1.0, enemy_dmg_mult: float = 1.0,
                 deck_mode: str = "all", charge_bonus: int = 0):
        # reward_mode 见下方说明
        #
        # deck_mode 决定卡组怎么来（这是之前漏掉的一环）：
        #   "start" —— 只有原版起始 10 张（4 种牌），用来复现早期的错误实验
        #   "all"   —— 8 种牌全在牌库（12 张），用来测每张牌的使用率
        #   "draft" —— 起始 10 张 + 每场胜利后随机补 1 张（模拟"三选一"，只是选择随机）
        #
        # enemy_hp_mult / enemy_dmg_mult 是「挑战模式」的难度系数。
        # 原版游戏里贪心打法就有 97.5% 通关率，AI 没有提升空间，
        # 所以用这两个系数做出有梯度的难度（这属于我加的挑战模式，不是原游戏规则）。
        self.reward_mode = reward_mode
        self.max_turns = max_turns
        self.enemy_hp_mult = enemy_hp_mult
        self.enemy_dmg_mult = enemy_dmg_mult
        self.deck_mode = deck_mode
        # 蓄力斩的改版强度：0 = 原版（2 费 10 伤），>0 = 敌人意图为攻击时额外加伤
        self.charge_bonus = charge_bonus

        # 三套奖励系数，具体数值放在这里，方便对照实验
        self.win_reward = {"v1": 1.0, "v2": 1.0, "v3": 5.0}[reward_mode]
        self.dmg_coef = {"v1": 0.0, "v2": 0.01, "v3": 0.002}[reward_mode]
        self.block_coef = {"v1": 0.0, "v2": 0.01, "v3": 0.002}[reward_mode]
        self.survive_coef = {"v1": 0.0, "v2": 0.005, "v3": 0.0}[reward_mode]
        self.turn_penalty = {"v1": 0.0, "v2": 0.0, "v3": -0.005}[reward_mode]

        self.rng = random.Random(seed)
        self.reset()

    # ---------------- 对局生命周期 ----------------
    def reset(self):
        self.player_hp = PLAYER_MAX_HP
        self.player_block = 0
        self.player_strength = 0
        self.energy = ENERGY_PER_TURN
        self.deck = list(START_DECK_ALL if self.deck_mode != "start" else START_DECK)
        self.rng.shuffle(self.deck)
        self.enemy_index = 0
        self.turn_count = 0
        self.done = False
        self.result = None      # "win" / "lose" / None
        self._step_reward = 0.0
        self._start_battle()
        self._begin_player_turn()
        return self._obs()

    def _start_battle(self):
        d = ENEMIES[self.enemy_index]
        self.enemy_def = d
        self.enemy_max_hp = max(1, round(d["hp"] * self.enemy_hp_mult))
        self.enemy_hp = self.enemy_max_hp
        self.enemy_block = 0
        self.enemy_strength = 0
        self.intent_idx = 0
        self.intent = self._roll_intent()
        self.draw_pile = list(self.deck)
        self.rng.shuffle(self.draw_pile)
        self.hand = []
        self.discard_pile = []
        self.player_block = 0
        self.player_strength = 0

    def _begin_player_turn(self):
        self.player_block = 0            # 我的格挡只在敌人回合有效
        self.energy = ENERGY_PER_TURN
        self._draw(DRAW_PER_TURN)
        self.turn_count += 1

    def _draw(self, n: int):
        for _ in range(n):
            if not self.draw_pile:
                if not self.discard_pile:
                    break
                self.draw_pile = self.discard_pile
                self.discard_pile = []
                self.rng.shuffle(self.draw_pile)
            self.hand.append(self.draw_pile.pop())

    def _roll_intent(self):
        d = self.enemy_def
        if "pattern" in d:
            return d["pattern"][self.intent_idx % len(d["pattern"])]
        total = sum(m["weight"] for m in d["moves"])
        r = self.rng.random() * total
        for m in d["moves"]:
            r -= m["weight"]
            if r <= 0:
                return m
        return d["moves"][-1]

    # ---------------- 主接口 ----------------
    def step(self, action: int):
        assert not self.done, "对局已结束，请先 reset()"
        self._step_reward = 0.0
        truncated = False

        if action == self.END_TURN:
            self._end_turn()
        else:
            card = CARD_ORDER[action]
            if not self._can_play(card):
                # 非法动作：不判负，只扣一点分，让训练时学会别乱点
                # 注意也要检查回合上限，否则一直点非法动作会让对局永远不结束
                over = self.turn_count > self.max_turns
                if over:
                    self.done = True
                return (self._obs(), -0.01, self.done, over,
                        {"illegal": True, "stage": self.enemy_index + 1})
            self._play_card(card)

        if not self.done and self.turn_count > self.max_turns:
            truncated = True
            self.done = True

        info = {
            "stage": self.enemy_index + 1,
            "turn": self.turn_count,
            "result": self.result,
            "player_hp": self.player_hp,
        }
        return self._obs(), self._step_reward, self.done, truncated, info

    def action_masks(self):
        """哪些动作现在能点。True = 能点。这是防止 AI 乱点废牌的关键。"""
        mask = [self._can_play(c) for c in CARD_ORDER]
        mask.append(True)          # 结束回合永远能点
        return mask

    def legal_actions(self):
        return [i for i, ok in enumerate(self.action_masks()) if ok]

    def _can_play(self, card: str) -> bool:
        return card in self.hand and CARD_DEFS[card]["cost"] <= self.energy

    # ---------------- 出牌 ----------------
    def _play_card(self, card: str):
        d = CARD_DEFS[card]
        self.energy -= d["cost"]
        self.hand.remove(card)
        self.discard_pile.append(card)

        if d["kind"] == "attack":
            # 蓄力斩改版：敌人本回合意图为攻击时，额外 +charge_bonus 伤害（绑定意图系统的反制牌）
            bonus = 0
            if self.charge_bonus and card == "charge" and self.intent["kind"] == "attack":
                bonus = self.charge_bonus
            for _ in range(d.get("times", 1)):
                self._hit_enemy(d["dmg"] + self.player_strength + bonus, d.get("pierce", False))
        elif d["kind"] == "skill":
            self.player_block += d["block"]
        elif d["kind"] == "power":
            self.player_strength += d["strength"]

        if self.enemy_hp <= 0:
            self._on_enemy_defeated()

    def _hit_enemy(self, dmg: int, pierce: bool):
        remaining = dmg
        if not pierce and self.enemy_block > 0:
            absorbed = min(self.enemy_block, remaining)
            self.enemy_block -= absorbed
            remaining -= absorbed
        self.enemy_hp -= remaining
        self._step_reward += self.dmg_coef * dmg

    def _on_enemy_defeated(self):
        self.player_hp = min(PLAYER_MAX_HP, self.player_hp + HEAL_AFTER_WIN)
        if self.enemy_index >= len(ENEMIES) - 1:
            self.done = True
            self.result = "win"
            self._step_reward += self.win_reward
            return
        if self.deck_mode == "draft":
            self.deck.append(self.rng.choice(REWARD_POOL))   # 模拟"三选一"，选择随机
        self.enemy_index += 1
        self._start_battle()
        self._begin_player_turn()

    # ---------------- 结束回合 / 敌人出手 ----------------
    def _end_turn(self):
        self.discard_pile.extend(self.hand)
        self.hand = []
        self._enemy_turn()

    def _enemy_turn(self):
        self.enemy_block = 0                    # 敌方格挡只在它的回合内有效
        intent = self.intent

        if intent["kind"] == "attack":
            dmg = round((intent["value"] + self.enemy_strength) * self.enemy_dmg_mult)
            absorbed = min(self.player_block, dmg)
            self.player_block -= absorbed
            self.player_hp -= (dmg - absorbed)
            self._step_reward += self.block_coef * absorbed
        elif intent["kind"] == "block":
            self.enemy_block += intent["value"]
        elif intent["kind"] == "buff":
            self.enemy_strength += intent["value"]

        # 换下一个意图（Boss 走循环，其余重新抽）
        self.intent_idx += 1
        self.intent = self._roll_intent()

        if self.player_hp <= 0:
            self.done = True
            self.result = "lose"
            self._step_reward += -1.0
            return

        self._step_reward += self.survive_coef      # 活着就给一点分（v2 才有）
        self._step_reward += self.turn_penalty      # 拖回合要扣分（v3 才有）
        self._begin_player_turn()

    # ---------------- 观测 ----------------
    def _obs(self):
        hand_counts = [self.hand.count(c) / 3.0 for c in CARD_ORDER]
        intent = self.intent
        return [
            self.player_hp / PLAYER_MAX_HP,
            self.player_block / 20.0,
            self.player_strength / 10.0,
            self.energy / ENERGY_PER_TURN,
            max(0.0, self.enemy_hp) / self.enemy_max_hp,
            self.enemy_block / 15.0,
            self.enemy_strength / 10.0,
            1.0 if intent["kind"] == "attack" else 0.0,
            1.0 if intent["kind"] == "block" else 0.0,
            1.0 if intent["kind"] == "buff" else 0.0,
            intent["value"] / 20.0,
            (self.enemy_index + 1) / len(ENEMIES),
            len(self.draw_pile) / 20.0,
            len(self.discard_pile) / 20.0,
            *hand_counts,
            len(self.hand) / 10.0,
            len(self.deck) / 20.0,
            self.turn_count / 30.0,
        ]


# ============================================================
# 第 3 节 · 套上 gym 外壳（装了 gymnasium 才会生效）
# ============================================================
try:
    import numpy as np
    import gymnasium as gym
    from gymnasium import spaces

    class GymCardBattle(gym.Env):
        """给 Stable-Baselines3 用的标准环境。"""

        metadata = {"render_modes": []}

        def __init__(self, reward_mode: str = "v2", max_turns: int = 200,
                     enemy_hp_mult: float = 1.0, enemy_dmg_mult: float = 1.0,
                     deck_mode: str = "all", charge_bonus: int = 0):
            super().__init__()
            self.core = CardBattleEnv(reward_mode=reward_mode, max_turns=max_turns,
                                      enemy_hp_mult=enemy_hp_mult,
                                      enemy_dmg_mult=enemy_dmg_mult,
                                      deck_mode=deck_mode,
                                      charge_bonus=charge_bonus)
            self.action_space = spaces.Discrete(CardBattleEnv.NUM_ACTIONS)
            self.observation_space = spaces.Box(
                low=-1.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32
            )

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.core.rng.seed(seed)
            obs = self.core.reset()
            return np.asarray(obs, dtype=np.float32), {}

        def step(self, action):
            obs, reward, terminated, truncated, info = self.core.step(int(action))
            return np.asarray(obs, dtype=np.float32), float(reward), terminated, truncated, info

        def action_masks(self):
            return np.asarray(self.core.action_masks(), dtype=bool)

except ImportError:      # 没装 gymnasium 时不影响纯 Python 版本使用
    GymCardBattle = None


# ============================================================
# 第 4 节 · 自检：不装任何库就能跑
# ============================================================
def play_episode(env: CardBattleEnv, policy):
    """跑一局，返回 (结果, 打到第几关, 回合数)。"""
    env.reset()
    while True:
        action = policy(env)
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return env.result or "truncated", info["stage"], env.turn_count


def random_policy(env: CardBattleEnv) -> int:
    return env.rng.choice(env.legal_actions())


def _selftest(games: int, seed: int):
    from rule_bot import rule_policy

    print(f"{len(ENEMIES)} 关，玩家 {PLAYER_MAX_HP} 血，每回合 {ENERGY_PER_TURN} 能量抽 {DRAW_PER_TURN} 张")
    print("-" * 70)
    print(f"{'难度档':<6}{'敌人血量/伤害系数':<20}{'随机乱打':<12}{'规则bot':<12}")
    for name, cfg in DIFFICULTIES.items():
        cells = []
        for policy in (random_policy, rule_policy):
            wins = 0
            for i in range(games):
                env = CardBattleEnv(reward_mode="v1", seed=seed + i, **cfg)
                result, _, _ = play_episode(env, policy)
                wins += 1 if result == "win" else 0
            cells.append(f"{wins / games:.1%}")
        print(f"{name:<8}{cfg['enemy_hp_mult']:.1f} / {cfg['enemy_dmg_mult']:.1f}"
              f"{'':<12}{cells[0]:<14}{cells[1]:<12}")
    print("-" * 70)
    print("判断标准：规则 bot 应明显强于随机乱打；若两者差不多，说明环境写错了。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="用随机策略与规则策略各跑若干局")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.selftest:
        _selftest(args.games, args.seed)
    else:
        print(__doc__)
