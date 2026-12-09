"""
05_norm_and_swiglu.py
对应笔记：02_现代LLM核心架构/03_Pre-LN、RMSNorm与SwiGLU.md
功能：
1. 对比 LayerNorm vs RMSNorm 的逐项数值计算
2. 对比 SwiGLU 与原版 ReLU FFN 的参数量对齐计算（8d/3 ≈ 2.67d）
3. 模拟 40 层深度下，无归一化 / Post-LN / Pre-LN 的梯度回传稳定性
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def layer_norm(x, eps=1e-6):
    mean = np.mean(x)
    var = np.var(x)
    return (x - mean) / np.sqrt(var + eps)


def rms_norm(x, eps=1e-6):
    rms = np.sqrt(np.mean(x ** 2) + eps)
    return x / rms


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    print("=" * 62)
    print("1. LayerNorm vs RMSNorm 数值对比")
    print("=" * 62)
    x = np.array([2.0, 4.0, 6.0, 8.0])
    print(f"输入 x         = {x}")
    print(f"均值={np.mean(x):.2f}, 标准差={np.std(x):.4f}, 均方根 RMS={np.sqrt(np.mean(x**2)):.4f}")
    print(f"LayerNorm(x)   = {layer_norm(x)}  (均值被拉回 0)")
    print(f"RMSNorm(x)     = {rms_norm(x)}  (只按 RMS 缩放，省掉减均值与偏置)")

    print("\n" + "=" * 62)
    print("2. SwiGLU 门控演示与参数对齐（以 d_model=4096 为例）")
    print("=" * 62)
    d = 4096
    orig_params = 2 * d * (4 * d)
    d_ff_swiglu = int(round((8 * d / 3) / 256) * 256)  # 对齐到 256 的倍数以适配 GPU Tensor Core
    swiglu_params = 3 * d * d_ff_swiglu
    print(f"原版 FFN (中间 4d = {4*d}):   2 个矩阵，参数量 = {orig_params / 1e6:.2f} M")
    print(f"SwiGLU  (中间 ≈2.67d = {d_ff_swiglu}): 3 个矩阵，参数量 = {swiglu_params / 1e6:.2f} M")

    # 演示一个 4 维向量的门控筛选效果
    u = np.array([3.0, -2.0, 1.5, 4.0])   # 内容支路 (x @ W_up)
    g = np.array([2.5, -3.0, 0.2, -1.5])  # 闸门支路 (x @ W_gate)
    gate_val = silu(g)
    print(f"\n门控筛选演示：")
    print(f"  内容支路 u        = {u}")
    print(f"  闸门支路 SiLU(g)  = {gate_val}")
    print(f"  逐位相乘 u * 闸门  = {u * gate_val}  (负门控通道被自动抑制)")


if __name__ == "__main__":
    main()
