"""
10_tree_and_cnn_walkthrough.py
对应笔记：06_广义AI与前沿扩展/01_传统机器学习与专用视觉_XGBoost与CNN.md
功能：
1. 演示梯度提升树（GBDT / XGBoost 核心思想）：每棵新树专门拟合上一轮剩下的残差
2. 演示 3×3 卷积核（CNN 核心算子）在 6×6 图像上滑动检测垂直边缘
"""

import numpy as np


def demo_gbdt_residual():
    print("=" * 64)
    print("1. 梯度提升树（XGBoost 核心思想）：接力修正残差")
    print("=" * 64)
    # 4 个借款人的“真实违约风险分” y_true（特征：逾期次数）
    overdue = np.array([0, 1, 3, 5])
    y_true = np.array([10.0, 22.0, 68.0, 92.0])

    # 初始预测：所有人都先猜平均值
    pred = np.full_like(y_true, np.mean(y_true))
    print(f"真实风险分 y_true : {y_true}")
    print(f"初始基准预测 (均值): {pred}  | 残差 = {y_true - pred}")

    lr = 0.8
    # 第 1 棵树：按“逾期次数 >= 2”切一刀，左叶均值为 -32，右叶均值为 +32
    r1 = y_true - pred
    tree1 = np.where(overdue < 2, np.mean(r1[overdue < 2]), np.mean(r1[overdue >= 2]))
    pred = pred + lr * tree1
    print(f"第 1 棵树修正后   : {np.round(pred, 2)}  | 剩余残差 = {np.round(y_true - pred, 2)}")

    # 第 2 棵树：专门盯住上一轮剩下的残差，按“逾期次数 >= 4”细切
    r2 = y_true - pred
    tree2 = np.where(overdue < 4, np.mean(r2[overdue < 4]), np.mean(r2[overdue >= 4]))
    pred = pred + lr * tree2
    print(f"第 2 棵树修正后   : {np.round(pred, 2)}  | 剩余残差 = {np.round(y_true - pred, 2)}")


def demo_cnn_edge_filter():
    print("\n" + "=" * 64)
    print("2. 3×3 卷积核滑动检测垂直边缘（CNN 底层操作）")
    print("=" * 64)
    # 6×6 灰度图：左半边暗（像素值 10），右半边亮（像素值 90）
    img = np.array([
        [10, 10, 10, 90, 90, 90],
        [10, 10, 10, 90, 90, 90],
        [10, 10, 10, 90, 90, 90],
        [10, 10, 10, 90, 90, 90],
        [10, 10, 10, 90, 90, 90],
        [10, 10, 10, 90, 90, 90],
    ], dtype=float)

    # 垂直边缘检测卷积核：左边乘 -1，中间乘 0，右边乘 +1
    kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=float)

    # 滑动窗口逐点相乘再求和，输出 4×4 特征图
    out = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            patch = img[i:i + 3, j:j + 3]
            out[i, j] = np.sum(patch * kernel)

    print("输入 6×6 图像（左暗 10，右亮 90）经过 3×3 垂直边缘核后，输出 4×4 特征图：")
    print(out.astype(int))
    print("→ 结论：纯暗区与纯亮区输出全为 0，只有明暗交界边缘处高亮到 320！")


if __name__ == "__main__":
    demo_gbdt_residual()
    demo_cnn_edge_filter()
