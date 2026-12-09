"""
08_roofline_quant_paged.py
对应第 04 章：
  - 01_模型算子、算子融合与显存墙.md
  - 02_推理引擎_PagedAttention与量化.md
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def demo_roofline_prefill_vs_decode():
    print("=" * 68)
    print("1. H100 屋顶线分析：为什么 Prefill 吃算力、Decode 卡显存带宽？")
    print("=" * 68)
    # H100 FP16 Tensor Core 峰值算力 ~989 TFLOPS, HBM3 带宽 ~3.35 TB/s
    peak_tflops = 989.0
    bw_tbs = 3.35
    ridge_point = peak_tflops / bw_tbs  # 算术强度拐点 ≈ 295 FLOPs / Byte
    print(f"  H100 硬件拐点（算术强度 Ridge Point）≈ {ridge_point:.1f} FLOPs/Byte")
    print("  （低于该值 = 显存带宽卡脖子；高于该值 = GPU 算力核心吃满）\n")

    # 单个线性层矩阵乘：输入 (T 个 token, d=4096) @ 权重 (4096, 4096) FP16
    # FLOPs ≈ 2 * T * d^2；从 HBM 搬运字节 ≈ (权重 d^2 + 输入/输出 2*T*d) * 2 Bytes
    d = 4096
    for label, T in [("Decode (Batch=1, 吐1词)", 1), ("Decode (Batch=16)", 16), ("Decode (Batch=128)", 128), ("Prefill (1条 2048词)", 2048)]:
        flops = 2.0 * T * d * d
        bytes_moved = (d * d + 2.0 * T * d) * 2.0
        ai = flops / bytes_moved
        achieved_tflops = min(peak_tflops, ai * bw_tbs)
        util = achieved_tflops / peak_tflops * 100
        regime = "访存瓶颈 (Memory-Bound)" if ai < ridge_point else "算力瓶颈 (Compute-Bound)"
        print(f"  {label:22s} | 算术强度={ai:6.1f} F/B | 实际算力={achieved_tflops:5.1f} TFLOPS ({util:4.1f}%) | {regime}")


def quantize_symmetric_int4(w: np.ndarray):
    """对称 INT4 量化（范围 [-7, 7]）并反量化回浮点。"""
    scale = np.max(np.abs(w)) / 7.0
    q = np.clip(np.round(w / scale), -7, 7).astype(np.int8)
    deq = q * scale
    return q, scale, deq


def demo_quantization_outlier():
    print("\n" + "=" * 68)
    print("2. INT4 量化误差对比：一个离群大数如何毁掉整层精度（分组量化解法）")
    print("=" * 68)
    # 8 个权重，其中前 7 个在 [-0.5, 0.5]，最后一个是离群值 14.0
    w = np.array([0.12, -0.35, 0.48, -0.18, 0.27, -0.44, 0.31, 14.00])

    # 方案 A：整组共用 1 个 scale（被 14.0 拉爆）
    q_all, s_all, deq_all = quantize_symmetric_int4(w)
    err_normal_all = np.mean(np.abs(w[:7] - deq_all[:7]))

    # 方案 B：拆成每 4 个数一组独立算 scale（分组量化 Group-wise）
    _, _, deq_g1 = quantize_symmetric_int4(w[:4])
    _, _, deq_g2 = quantize_symmetric_int4(w[4:])
    deq_grp = np.concatenate([deq_g1, deq_g2])
    err_normal_grp = np.mean(np.abs(w[:7] - deq_grp[:7]))

    print(f"  原始权重         : {w}")
    print(f"  整组 INT4 还原   : {deq_all}  (前7个正常权重全被压成 0！平均误差={err_normal_all:.4f})")
    print(f"  分组 INT4 还原   : {deq_grp}  (前半组精度完全保住！前7个平均误差={err_normal_grp:.4f})")


if __name__ == "__main__":
    demo_roofline_prefill_vs_decode()
    demo_quantization_outlier()
