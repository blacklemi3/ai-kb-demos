"""
12_gnn_message_passing.py
对应笔记：06_广义AI与前沿扩展/03_科学智能_AI_for_Science.md
功能：
在 4 原子链状分子图 (0-1-2-3) 上演示 1 轮图神经网络（GNN）消息传递：
每个原子通过聚合相连化学键邻居的特征来更新自身表示。
"""

import numpy as np

np.set_printoptions(precision=3, suppress=True)


def demo_gnn():
    print("=" * 62)
    print("4 原子分子图 GNN 消息传递（结构：原子0 — 原子1 — 原子2 — 原子3）")
    print("=" * 62)

    # 每个原子的初始 3 维特征：[原子序数归一化, 电负性, 价电子数归一化]
    H = np.array([
        [0.6, 0.5, 0.4],  # 原子 0 (C)
        [0.6, 0.5, 0.4],  # 原子 1 (C)
        [0.8, 0.9, 0.6],  # 原子 2 (O，强电负性氧原子)
        [0.1, 0.3, 0.1],  # 原子 3 (H)
    ])

    # 邻接表（化学键连接关系，含自环）
    neighbors = {
        0: [0, 1],
        1: [0, 1, 2],
        2: [1, 2, 3],
        3: [2, 3],
    }

    # 1 轮消息传递：每个节点聚合自己和直接相邻原子的平均特征
    H_next = np.zeros_like(H)
    for node, nbrs in neighbors.items():
        H_next[node] = np.mean(H[nbrs], axis=0)

    print("更新前特征 H（原子 0 与原子 1 完全一样，分不清谁挨着氧原子）：")
    for i, row in enumerate(H):
        print(f"  原子 {i}: {row}")

    print("\n1 轮消息传递后 H_next（原子 1 吸收了氧原子 2 的电负性特征，与原子 0 区分开）：")
    for i, row in enumerate(H_next):
        print(f"  原子 {i}: {row}")


if __name__ == "__main__":
    demo_gnn()
