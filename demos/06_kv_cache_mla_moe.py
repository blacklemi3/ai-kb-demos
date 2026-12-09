"""
06_kv_cache_mla_moe.py
对应笔记：02_现代LLM核心架构/04_KV_Cache、GQA、MLA与MoE.md
功能：
1. 计算 70B 模型在 MHA / GQA / MQA / MLA 下的真实 KV Cache 显存账单
2. 数值证明 MLA 矩阵吸收（Absorb）：不解压 K 直接在低维潜空间算注意力，误差 < 1e-12
3. 演示 MoE 路由器（Router）选 Top-2 专家加权求和
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def demo_kv_cache_bill():
    print("=" * 68)
    print("1. 70B 模型 KV Cache 显存账单（80 层, 64 头, d_head=128, Batch=8, FP16）")
    print("=" * 68)
    layers, heads, d_head, batch, dtype_bytes = 80, 64, 128, 8, 2
    for seq_k in [4, 32, 128]:
        seq = seq_k * 1024
        mha_gb = (2 * layers * heads * d_head * seq * batch * dtype_bytes) / (1024 ** 3)
        gqa8_gb = mha_gb / 8.0
        mqa_gb = mha_gb / 64.0
        # MLA 缓存低维潜向量 c_t (d_c=512) + 解耦 RoPE 维度 (64) = 576 维/层
        mla_gb = (layers * 576 * seq * batch * dtype_bytes) / (1024 ** 3)
        print(
            f"  上下文 {seq_k:3d}K | MHA: {mha_gb:6.1f} GB | GQA(8组): {gqa8_gb:5.1f} GB | "
            f"MLA: {mla_gb:5.2f} GB | MQA: {mqa_gb:4.2f} GB"
        )


def demo_mla_matrix_absorb():
    print("\n" + "=" * 68)
    print("2. MLA 矩阵吸收（Matrix Absorption）数值等价验证")
    print("=" * 68)
    rng = np.random.default_rng(7)
    d_model, d_k, d_c = 16, 8, 4  # 缩微维度：输入 16 维 → 压缩成 4 维潜向量 c_t

    h_q = rng.standard_normal((1, d_model))   # 当前新来的词
    h_hist = rng.standard_normal((5, d_model))  # 历史 5 个词

    W_Q = rng.standard_normal((d_model, d_k))
    W_DKV = rng.standard_normal((d_model, d_c))  # 下投影压缩矩阵
    W_UK = rng.standard_normal((d_c, d_k))       # 上投影还原 K 矩阵

    # 显存里只存压缩包 c_hist (5, d_c=4)
    c_hist = h_hist @ W_DKV

    # 方式 A（显式解压）：先用 W_UK 把历史压缩包还原成完整 K，再算 q @ K^T
    q = h_q @ W_Q                     # (1, 8)
    K_restored = c_hist @ W_UK        # (5, 8) ← 解压出庞大的 K
    scores_explicit = q @ K_restored.T

    # 方式 B（矩阵吸收）：利用乘法结合律，把 W_UK^T 提前乘进 W_Q，推理时零解压！
    W_Q_absorbed = W_Q @ W_UK.T       # (16, 4) ← 离线合并好的权重
    q_latent = h_q @ W_Q_absorbed     # (1, 4)
    scores_absorbed = q_latent @ c_hist.T

    max_diff = np.max(np.abs(scores_explicit - scores_absorbed))
    print(f"  显式解压得分: {scores_explicit[0]}")
    print(f"  矩阵吸收得分: {scores_absorbed[0]}")
    print(f"  最大数值误差: {max_diff:.2e}  （数学上严格等价！）")


def demo_moe_router():
    print("\n" + "=" * 68)
    print("3. MoE 路由派单演示（4 个专家，只激活 Top-2）")
    print("=" * 68)
    # 路由器对 4 个专家的原始打分
    router_logits = np.array([0.4, 2.6, -0.5, 1.9])
    # 只取 Top-2 专家索引
    top2_idx = np.argsort(router_logits)[-2:][::-1]
    top2_logits = router_logits[top2_idx]
    e = np.exp(top2_logits - np.max(top2_logits))
    gates = e / np.sum(e)

    # 假设每个专家算出的 3 维输出向量
    expert_outputs = {
        1: np.array([1.0, 2.0, 0.5]),  # 专家 #1
        3: np.array([0.2, 0.8, 1.5]),  # 专家 #3
    }
    y = gates[0] * expert_outputs[top2_idx[0]] + gates[1] * expert_outputs[top2_idx[1]]
    print(f"  4 个专家原始打分: {router_logits}")
    print(f"  选中 Top-2 专家 : Expert #{top2_idx[0]} (权重 {gates[0]:.2%}), Expert #{top2_idx[1]} (权重 {gates[1]:.2%})")
    print(f"  其余 2 个专家休眠不参与计算 → 融合输出 y = {y}")


if __name__ == "__main__":
    demo_kv_cache_bill()
    demo_mla_matrix_absorb()
    demo_moe_router()
