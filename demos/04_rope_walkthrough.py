"""
04_rope_walkthrough.py
对应笔记：02_现代LLM核心架构/02_位置编码与RoPE.md
功能：
1. 20 行纯 NumPy 实现 RoPE（二维配对旋转）
2. 实测验证：绝对位置 (2, 5) 与 (10, 13) 的相对距离都是 3，旋转后的点积精确相等！
3. 展示不同维度的“时钟转速”（低维转得快管局部，高维转得慢管长距离）
"""

import numpy as np


def apply_rope(vec: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """对 d 维向量两两配对做二维旋转。"""
    d = len(vec)
    out = np.zeros_like(vec, dtype=np.float64)
    for i in range(0, d, 2):
        # 第 i/2 对平面的基础角速度 theta_i = base^(-i/d)
        freq = base ** (-i / d)
        angle = pos * freq
        c, s = np.cos(angle), np.sin(angle)
        x, y = vec[i], vec[i + 1]
        out[i] = x * c - y * s
        out[i + 1] = x * s + y * c
    return out


def main():
    q = np.array([1.2, 0.5, -0.8, 1.4])
    k = np.array([0.7, -0.9, 1.1, 0.6])

    print("=" * 62)
    print("验证 1：绝对位置不同，但相对距离相同 (n - m = 3)")
    print("=" * 62)
    for (m, n) in [(2, 5), (10, 13), (100, 103), (2000, 2003)]:
        q_rot = apply_rope(q, m)
        k_rot = apply_rope(k, n)
        dot_val = np.dot(q_rot, k_rot)
        print(f"  位置 m={m:4d}, n={n:4d} (间距={n-m})  →  dot(RoPE(q,m), RoPE(k,n)) = {dot_val:.10f}")

    print("\n" + "=" * 62)
    print("验证 2：换一个相对距离 (n - m = 1 vs 3 vs 10)，点积立刻变化")
    print("=" * 62)
    for delta in [0, 1, 3, 10, 50]:
        dot_val = np.dot(apply_rope(q, 5), apply_rope(k, 5 + delta))
        print(f"  相对距离 delta={delta:2d}  →  dot = {dot_val:+.6f}")

    print("\n" + "=" * 62)
    print("验证 3：64 维向量不同通道的“时钟转速”（base=10000）")
    print("=" * 62)
    d = 64
    for pair_idx in [0, 8, 16, 24, 31]:
        freq = 10000.0 ** (-2 * pair_idx / d)
        period = 2 * np.pi / freq
        print(f"  第 {pair_idx:2d} 对平面：每步转 {np.degrees(freq):8.4f}°，转满一圈需 {period:10.1f} 个 token")


if __name__ == "__main__":
    main()
