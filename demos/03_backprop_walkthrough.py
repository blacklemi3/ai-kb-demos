"""
03_backprop_walkthrough.py
对应笔记：01_数学与学习本质/02_损失函数、反向传播与梯度下降.md
功能：
1. 拿一个只有 2 个权重 (w1, w2) 的极简网络，完整打印第 1 步前向传播、交叉熵损失、链式法则求偏导、权重更新
2. 连续跑 15 步，展示预测概率从 0.27 爬升到 0.96、Loss 从 1.31 降到 0.04
"""

import numpy as np


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def run_walkthrough():
    # 输入特征 x = [1.0, 2.0]（比如代表上下文 "猫追"）
    # 词表只有 2 个候选词：0="狗"（正确答案），1="书"（错误答案）
    # 极简线性模型：
    #   score_狗 = w1 * x[0] + w2 * x[1]
    #   score_书 = 1.0（固定作为参照基准，便于手算追踪）
    x = np.array([1.0, 2.0])
    w = np.array([0.0, 0.0])  # 初始权重全为 0
    score_wrong = 1.0
    lr = 0.5

    print("=" * 68)
    print("极简网络训练追踪：输入 x=[1.0, 2.0]，目标词='狗'，学习率 lr=0.5")
    print("=" * 68)
    print(f"{'步数':>4} | {'w1':>7} | {'w2':>7} | {'score_狗':>8} | {'P(狗)':>7} | {'Loss':>7} | {'dL/dw1':>8} | {'dL/dw2':>8}")
    print("-" * 74)

    for step in range(1, 13):
        # 1. 前向传播：算打分与概率
        score_dog = w[0] * x[0] + w[1] * x[1]
        probs = softmax(np.array([score_dog, score_wrong]))
        p_dog = probs[0]

        # 2. 算交叉熵损失：L = -ln(P(正确答案))
        loss = -np.log(p_dog)

        # 3. 反向传播（链式法则）：
        #    dL / d(score_dog) = p_dog - 1  （预测概率离 1.0 还差多少！）
        #    dL / dw1 = (dL / d(score_dog)) * x[0]
        #    dL / dw2 = (dL / d(score_dog)) * x[1]
        dL_dscore = p_dog - 1.0
        grad_w1 = dL_dscore * x[0]
        grad_w2 = dL_dscore * x[1]

        print(
            f"{step:4d} | {w[0]:7.4f} | {w[1]:7.4f} | {score_dog:8.4f} | "
            f"{p_dog:7.4f} | {loss:7.4f} | {grad_w1:8.4f} | {grad_w2:8.4f}"
        )

        # 4. 梯度下降更新：沿梯度反方向挪一步
        w[0] -= lr * grad_w1
        w[1] -= lr * grad_w2


if __name__ == "__main__":
    run_walkthrough()
