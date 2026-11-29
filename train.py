# -*- coding: utf-8 -*-
"""
训练脚本
========================================
先装依赖：
    pip install -r requirements.txt

然后跑：
    python train.py --difficulty 困难 --timesteps 300000

训练过程中会在 models/<难度>/ 下不断存「存档」，
不同时间的存档 = 强弱不同的 AI，正好用来做难度分档。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from card_env import DIFFICULTIES, GymCardBattle, resolve_difficulty


def make_env(difficulty: str, reward_mode: str, rank: int, seed: int,
             deck_mode: str = "all", charge_bonus: int = 0):
    """造一个训练用环境；外面套一层「动作屏蔽」，没能量出的牌不让它点。"""
    cfg = DIFFICULTIES[difficulty]

    def _init():
        env = GymCardBattle(reward_mode=reward_mode, deck_mode=deck_mode,
                            charge_bonus=charge_bonus, **cfg)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return ActionMasker(env, lambda e: e.action_masks())

    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="困难",
                    help="简单/中等/困难，或 easy/medium/hard")
    ap.add_argument("--reward-mode", default="v3", choices=["v1", "v2", "v3"],
                    help="v1=只给输赢（稀疏，容易练不出来）/ v2=旧版塑造（会学会拖延）/ v3=修正版")
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=8, help="同时开几个环境并行采样")
    ap.add_argument("--ent-coef", type=float, default=0.01,
                    help="探索强度。调大（如 0.05）能让 AI 多试没试过的牌，治「策略坍缩」")
    ap.add_argument("--deck-mode", default="all", choices=["start", "all", "draft"],
                    help="卡组来源：start=只有原版10张 / all=8种牌全在牌库 / draft=战后随机补牌")
    ap.add_argument("--charge-bonus", type=int, default=0,
                    help="蓄力斩改版强度，0=原版（2费10伤），5=对攻击意图额外+5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    difficulty = resolve_difficulty(args.difficulty)

    out_dir = Path(args.out or f"models/{difficulty}_{args.reward_mode}")
    out_dir.mkdir(parents=True, exist_ok=True)

    env_fns = [make_env(difficulty, args.reward_mode, i, args.seed,
                        deck_mode=args.deck_mode, charge_bonus=args.charge_bonus)
               for i in range(args.n_envs)]
    venv = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    model = MaskablePPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        clip_range=0.2,
        verbose=1,
        tensorboard_log=str(out_dir / "tb"),
        seed=args.seed,
    )

    callbacks = [
        CheckpointCallback(
            save_freq=max(20_000 // args.n_envs, 1),
            save_path=str(out_dir),
            name_prefix=f"ckpt_{difficulty}",
        )
    ]

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(str(out_dir / "final"))
    print(f"\n训练完成，模型已存到 {out_dir / 'final.zip'}")
    print(f"看训练曲线：tensorboard --logdir {out_dir / 'tb'}")


if __name__ == "__main__":
    main()
