"""
11_rl_qlearning_walkthrough.py
对应笔记：06_广义AI与前沿扩展/02_深度强化学习与博弈搜索_从AlphaGo到决策智能.md
功能：
在一个 5 格走廊 [0]-[1]-[2]-[3]-[4(宝藏 +10)] 中演示 Q-Learning：
智能体一开始完全不知道宝藏在哪，仅靠延迟奖励，价值如何从终点一步步反传回起点。
"""

import numpy as np


def run_q_learning():
    # 5 个状态 (0..4)，状态 4 是终点宝藏 (+10)；动作：0=向左，1=向右
    n_states, n_actions = 5, 2
    Q = np.zeros((n_states, n_actions))
    alpha = 0.5   # 学习率
    gamma = 0.9   # 折扣因子（越远期的奖励折现越厉害）
    rng = np.random.default_rng(7)

    print("=" * 66)
    print("5 格走廊 Q-Learning：观察终点 +10 奖励如何逐轮反传回起点")
    print("=" * 66)
    print(f"{'训练局数':>6} | {'格0向右Q':>9} | {'格1向右Q':>9} | {'格2向右Q':>9} | {'格3向右Q':>9}")
    print("-" * 56)

    for ep in range(1, 31):
        s = 0
        while s != 4:
            # epsilon-greedy：20% 随机探索，80% 按当前最高 Q 值走
            if rng.random() < 0.2:
                a = int(rng.integers(0, 2))
            else:
                a = int(np.argmax(Q[s]))

            s_next = max(0, s - 1) if a == 0 else min(4, s + 1)
            reward = 10.0 if s_next == 4 else -0.1  # 只有到达终点才有大奖励

            # Bellman 贝尔曼更新：当前估值向「即时奖励 + 折扣后的下一格最佳估值」靠拢
            target = reward + (0.0 if s_next == 4 else gamma * np.max(Q[s_next]))
            Q[s, a] += alpha * (target - Q[s, a])
            s = s_next

        if ep in (1, 3, 5, 10, 20, 30):
            print(f"{ep:6d} | {Q[0,1]:9.3f} | {Q[1,1]:9.3f} | {Q[2,1]:9.3f} | {Q[3,1]:9.3f}")

    print("\n理论最优向右价值参考：[7.019, 7.910, 8.900, 10.000]")


if __name__ == "__main__":
    run_q_learning()
