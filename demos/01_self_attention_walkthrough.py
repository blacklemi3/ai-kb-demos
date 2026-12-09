"""
01_self_attention_walkthrough.py
对应笔记：02_现代LLM核心架构/01_Self-Attention全解.md

功能：
1. 完整复现笔记中 ["猫", "追", "狗"] 的 3×4 微型 Self-Attention 手算全过程
2. 演示多头注意力（2 Heads, d_k=2）的张量维度拆分与拼接
3. 实测验证：去掉 1/sqrt(d_k) 缩放后，Softmax 梯度如何随维度 d_k 迅速归零
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定版 Softmax：先减去每行最大值，防止 exp 溢出。"""
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def part1_single_head_walkthrough():
    print("=" * 64)
    print("第一部分：3×4 单头 Self-Attention 逐步数值追踪")
    print("=" * 64)

    tokens = ["猫", "追", "狗"]

    # 输入词向量 X，shape = (N=3, d_model=4)
    X = np.array([
        [1.0, 0.0, 1.0, 0.0],  # 猫
        [0.0, 1.0, 1.0, 0.0],  # 追
        [1.0, 1.0, 0.0, 1.0],  # 狗
    ])

    # 三个线性投影矩阵 W_Q, W_K, W_V，shape = (4, 4)
    W_Q = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ])
    W_K = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
    ])
    W_V = np.array([
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.5],
        [0.5, 0.5, 0.0, 0.0],
    ])

    # 1. 线性投影：得到 Q, K, V
    Q = X @ W_Q  # (3, 4)
    K = X @ W_K  # (3, 4)
    V = X @ W_V  # (3, 4)
    print(f"Tokens: {tokens}")
    print(f"\n[1] Q = X @ W_Q, shape={Q.shape}:\n{Q}")
    print(f"\n[1] K = X @ W_K, shape={K.shape}:\n{K}")
    print(f"\n[1] V = X @ W_V, shape={V.shape}:\n{V}")

    # 2. 原始相似度打分：S = Q @ K^T
    scores = Q @ K.T  # (3, 3)
    print(f"\n[2] 原始点积得分 S = Q @ K^T, shape={scores.shape}:\n{scores}")

    # 3. 缩放：除以 sqrt(d_k) = sqrt(4) = 2.0
    d_k = Q.shape[-1]
    scaled_scores = scores / np.sqrt(d_k)
    print(f"\n[3] 缩放得分 S / sqrt({d_k}):\n{scaled_scores}")

    # 4. 因果掩码（Causal Mask）：屏蔽右上角未来位置 j > i
    N = X.shape[0]
    causal_mask = np.triu(np.ones((N, N), dtype=bool), k=1)
    masked_scores = np.where(causal_mask, -np.inf, scaled_scores)
    print(f"\n[4] 加因果掩码后的得分:\n{masked_scores}")

    # 5. Softmax 归一化为注意力概率矩阵 A
    attn_weights = softmax(masked_scores, axis=-1)
    print(f"\n[5] 注意力权重矩阵 A = softmax(masked_scores):\n{attn_weights}")
    print(f"    各行求和校验: {attn_weights.sum(axis=-1)}")

    # 6. 加权聚合 Value：O = A @ V
    output = attn_weights @ V  # (3, 4)
    print(f"\n[6] 最终输出 O = A @ V, shape={output.shape}:\n{output}")

    return X, W_Q, W_K, W_V


def part2_multi_head_walkthrough(X, W_Q, W_K, W_V):
    print("\n" + "=" * 64)
    print("第二部分：多头注意力（H=2 个头，每个头 d_k=2）的维度拆分")
    print("=" * 64)

    N, d_model = X.shape
    H = 2
    d_k = d_model // H  # 2

    # 同样先算完整投影，再 reshape 拆头：(N, d_model) -> (N, H, d_k) -> (H, N, d_k)
    Q = (X @ W_Q).reshape(N, H, d_k).transpose(1, 0, 2)  # (2, 3, 2)
    K = (X @ W_K).reshape(N, H, d_k).transpose(1, 0, 2)  # (2, 3, 2)
    V = (X @ W_V).reshape(N, H, d_k).transpose(1, 0, 2)  # (2, 3, 2)

    causal_mask = np.triu(np.ones((N, N), dtype=bool), k=1)

    head_outputs = []
    for h in range(H):
        s_h = (Q[h] @ K[h].T) / np.sqrt(d_k)  # (3, 3)
        s_h = np.where(causal_mask, -np.inf, s_h)
        a_h = softmax(s_h, axis=-1)
        o_h = a_h @ V[h]  # (3, 2)
        head_outputs.append(o_h)
        print(f"\nHead {h} (负责维度 {h*d_k}..{(h+1)*d_k-1}) 注意力权重 A_{h}:\n{a_h}")

    # 拼回 (N, d_model)
    concat = np.concatenate(head_outputs, axis=-1)  # (3, 4)
    print(f"\n双头拼接后 Concat(O_0, O_1), shape={concat.shape}:\n{concat}")


def part3_scaling_gradient_experiment():
    print("\n" + "=" * 64)
    print("第三部分：实验验证——去掉 1/sqrt(d_k) 会发生什么？")
    print("=" * 64)

    rng = np.random.default_rng(42)
    seq_len = 16
    trials = 400

    print(f"{'d_k':>6} | {'未缩放点积方差':>14} | {'未缩放梯度范数':>14} | {'缩放后点积方差':>14} | {'缩放后梯度范数':>14}")
    print("-" * 76)

    for d_k in [4, 16, 64, 128, 512]:
        var_raw_list, var_scl_list = [], []
        grad_raw_list, grad_scl_list = [], []

        for _ in range(trials):
            q = rng.standard_normal(d_k)
            K = rng.standard_normal((seq_len, d_k))
            raw = K @ q
            scl = raw / np.sqrt(d_k)

            var_raw_list.append(np.var(raw))
            var_scl_list.append(np.var(scl))

            # Softmax 对输入 logits 的 Jacobian 矩阵 J = diag(p) - p p^T
            # 其 Frobenius 范数衡量梯度能否有效回传（趋近 0 表示梯度消失）
            p_raw = softmax(raw)
            J_raw = np.diag(p_raw) - np.outer(p_raw, p_raw)
            grad_raw_list.append(np.linalg.norm(J_raw, ord="fro"))

            p_scl = softmax(scl)
            J_scl = np.diag(p_scl) - np.outer(p_scl, p_scl)
            grad_scl_list.append(np.linalg.norm(J_scl, ord="fro"))

        print(
            f"{d_k:6d} | {np.mean(var_raw_list):14.2f} | {np.mean(grad_raw_list):14.5f} | "
            f"{np.mean(var_scl_list):14.2f} | {np.mean(grad_scl_list):14.5f}"
        )


if __name__ == "__main__":
    X, W_Q, W_K, W_V = part1_single_head_walkthrough()
    part2_multi_head_walkthrough(X, W_Q, W_K, W_V)
    part3_scaling_gradient_experiment()
