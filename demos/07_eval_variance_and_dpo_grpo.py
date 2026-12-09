"""
07_eval_variance_and_dpo_grpo.py
对应第 03 章：
  - 01_预训练动力学与随机性.md
  - 02_后训练对齐_SFT与DPO.md
  - 03_推理模型范式_RLVR与GRPO.md
"""

import numpy as np


def demo_eval_standard_error():
    print("=" * 66)
    print("1. 评测集样本量与统计噪声（95% 置信误差界 ≈ ±1.96 * SE）")
    print("=" * 66)
    p = 0.70
    for n in [100, 200, 500, 1000, 5000, 14000]:
        se = np.sqrt(p * (1 - p) / n)
        margin = 1.96 * se
        print(f"  题目数 n={n:5d} (假设正确率 70%) → 标准误 SE={se*100:4.2f}%，95%波动区间 ±{margin*100:4.2f}%")


def demo_dpo_loss():
    print("\n" + "=" * 66)
    print("2. DPO 损失函数数值直觉（无需单独训奖励模型）")
    print("=" * 66)
    # 假设策略模型与参考模型对“好回答 y_w”和“差回答 y_l”的对数概率和
    beta = 0.1
    cases = [
        ("初始状态（和参考模型一样）", -10.0, -10.0, -10.0, -10.0),
        ("学对了（提高好回答概率、压低差回答）", -8.0, -10.0, -13.0, -10.0),
        ("学反了（好回答变低、差回答变高）", -13.0, -10.0, -8.0, -10.0),
    ]
    for desc, lw, lw_ref, ll, ll_ref in cases:
        # 隐式奖励差 = beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))]
        margin = beta * ((lw - lw_ref) - (ll - ll_ref))
        loss = -np.log(1.0 / (1.0 + np.exp(-margin)))
        print(f"  {desc:22s} | 隐式奖励差={margin:+.2f} | DPO Loss={loss:.4f}")


def demo_grpo_advantage():
    print("\n" + "=" * 66)
    print("3. GRPO 组内相对优势（同一道数学题采样 8 条草稿，按对错给 0/1 奖）")
    print("=" * 66)
    # 8 条解题草稿的最终判卷结果：3 条做对(1)，5 条做错(0)
    rewards = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    mean_r = np.mean(rewards)
    std_r = np.std(rewards) + 1e-8
    advantages = (rewards - mean_r) / std_r
    print(f"  8 条草稿判卷结果 : {rewards.astype(int).tolist()}")
    print(f"  组内平均正确率   : {mean_r:.3f}, 标准差: {std_r:.3f}")
    print("  归一化相对优势 A_i（正数鼓励、负数抑制）：")
    for i, (r, a) in enumerate(zip(rewards, advantages)):
        tag = "✓ 强化这条推理路径" if a > 0 else "× 压低这条错误路径"
        print(f"    草稿 #{i+1} | 奖励={int(r)} | 优势 A={a:+.3f} | {tag}")


if __name__ == "__main__":
    demo_eval_standard_error()
    demo_dpo_loss()
    demo_grpo_advantage()
