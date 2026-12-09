"""
00_transformer_block_walkthrough.py
用纯 NumPy 手写一台完整的迷你现代 Decoder-only Transformer（LLaMA / Qwen 风格）：
  Token IDs -> Embedding -> L 层 [RMSNorm + RoPE Causal Attention + 残差 + RMSNorm + SwiGLU FFN + 残差]
  -> Final RMSNorm -> LM Head -> Softmax 采样下一个词

同时打印：
  1. 一句话穿过整机每一步的精确数组形状（Tensor Shape）与数值范数；
  2. 真实 8B 规模模型的参数分布账单（为什么 FFN 占约 2/3 参数）。
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """对 [N, n_heads, d_head] 做旋转位置编码（两两配对旋转）。"""
    seq_len, _, d_head = x.shape
    half = d_head // 2
    pos = np.arange(seq_len)[:, None]
    freqs = 1.0 / (base ** (np.arange(0, d_head, 2) / d_head))[None, :]
    angles = pos * freqs  # [N, half]
    cos_a = np.cos(angles)[:, None, :]
    sin_a = np.sin(angles)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], axis=-1)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def transformer_block(x: np.ndarray, layer_w: dict, n_heads: int, layer_idx: int) -> np.ndarray:
    seq_len, d_model = x.shape
    d_head = d_model // n_heads

    # ---------- 子层 1：Pre-LN -> Causal Self-Attention (词与词横向交流) -> 残差 ----------
    h = rms_norm(x, layer_w["norm1"])
    q = (h @ layer_w["Wq"]).reshape(seq_len, n_heads, d_head)
    k = (h @ layer_w["Wk"]).reshape(seq_len, n_heads, d_head)
    v = (h @ layer_w["Wv"]).reshape(seq_len, n_heads, d_head)

    q = apply_rope(q)
    k = apply_rope(k)

    # [n_heads, N, d_head]
    qh = np.transpose(q, (1, 0, 2))
    kh = np.transpose(k, (1, 0, 2))
    vh = np.transpose(v, (1, 0, 2))

    scores = (qh @ np.transpose(kh, (0, 2, 1))) / np.sqrt(d_head)
    mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)
    weights = softmax(scores + mask[None, :, :], axis=-1)
    attn_out = np.transpose(weights @ vh, (1, 0, 2)).reshape(seq_len, d_model) @ layer_w["Wo"]
    x = x + attn_out  # 残差高速路 1

    # ---------- 子层 2：Pre-LN -> SwiGLU FFN (每个词各自纵向消化) -> 残差 ----------
    h2 = rms_norm(x, layer_w["norm2"])
    ffn_out = (silu(h2 @ layer_w["W_gate"]) * (h2 @ layer_w["W_up"])) @ layer_w["W_down"]
    x = x + ffn_out  # 残差高速路 2

    print(
        f"  [Layer {layer_idx}] 走出 Block -> shape={x.shape}, "
        f"attn增量范数={np.linalg.norm(attn_out):.3f}, "
        f"ffn增量范数={np.linalg.norm(ffn_out):.3f}, "
        f"残差流总范数={np.linalg.norm(x):.3f}"
    )
    return x


def init_mini_llm(vocab_size=8, d_model=8, d_ff=22, n_layers=2, seed=42):
    rng = np.random.default_rng(seed)
    scale = 0.25
    model = {
        "embed": rng.normal(0, scale, (vocab_size, d_model)),
        "layers": [],
        "final_norm": np.ones(d_model),
        "lm_head": rng.normal(0, scale, (d_model, vocab_size)),
    }
    for _ in range(n_layers):
        model["layers"].append({
            "norm1": np.ones(d_model),
            "Wq": rng.normal(0, scale, (d_model, d_model)),
            "Wk": rng.normal(0, scale, (d_model, d_model)),
            "Wv": rng.normal(0, scale, (d_model, d_model)),
            "Wo": rng.normal(0, scale, (d_model, d_model)),
            "norm2": np.ones(d_model),
            "W_gate": rng.normal(0, scale, (d_model, d_ff)),
            "W_up": rng.normal(0, scale, (d_model, d_ff)),
            "W_down": rng.normal(0, scale, (d_ff, d_model)),
        })
    return model


def forward_mini_llm(token_ids, model, vocab, n_heads=2):
    print("=" * 68)
    print(f"输入文本: {[vocab[i] for i in token_ids]}  ->  Token IDs: {token_ids}")
    x = model["embed"][token_ids]  # 查表得到 [N, d_model]
    print(f"  [Embedding] 查表后 -> shape={x.shape}, 初始范数={np.linalg.norm(x):.3f}")

    for idx, layer_w in enumerate(model["layers"]):
        x = transformer_block(x, layer_w, n_heads=n_heads, layer_idx=idx)

    x_final = rms_norm(x, model["final_norm"])
    logits = x_final @ model["lm_head"]  # [N, vocab_size]
    print(f"  [LM Head]   投影回词表 -> shape={logits.shape}")

    # 预测下一个词只需要取“最后一个词”对应的那一行 Logits
    last_logits = logits[-1]
    probs = softmax(last_logits)
    pred_id = int(np.argmax(probs))
    print(f"  [Next Token] 最后一个词的词表概率分布: {np.round(probs, 3)}")
    print(f"  [采样输出]  概率最高 -> id={pred_id} ('{vocab[pred_id]}', p={probs[pred_id]:.3f})")
    return pred_id


def real_world_8b_param_bill():
    print("\n" + "=" * 68)
    print("附：真实 8B 现代 Decoder-only 模型（参考 Llama-3 8B 规格）参数去哪了？")
    V, d, L, n_q, n_kv, d_ff = 128256, 4096, 32, 32, 8, 14336
    d_head = d // n_q

    p_embed = V * d
    p_attn_per_layer = (d * (n_q * d_head)) + 2 * (d * (n_kv * d_head)) + ((n_q * d_head) * d)
    p_ffn_per_layer = 3 * d * d_ff
    p_norm_per_layer = 2 * d
    p_lm_head = d * V

    total_attn = L * p_attn_per_layer
    total_ffn = L * p_ffn_per_layer
    total_norm = L * p_norm_per_layer + d
    total = p_embed + total_attn + total_ffn + total_norm + p_lm_head

    rows = [
        ("Embedding 词表查表", p_embed),
        ("32 层 Attention (GQA 32/8)", total_attn),
        ("32 层 FFN (SwiGLU)", total_ffn),
        ("所有 RMSNorm 缩放参数", total_norm),
        ("LM Head 输出分类头", p_lm_head),
    ]
    for name, cnt in rows:
        print(f"  {name:<28s}: {cnt/1e9:6.3f} B  ({cnt/total*100:5.1f}%)")
    print(f"  {'总参数量':<28s}: {total/1e9:6.3f} B  (100.0%)")


if __name__ == "__main__":
    vocab = ["中国", "的", "首都", "是", "北京", "上海", "。", "！"]
    model = init_mini_llm(vocab_size=len(vocab), d_model=8, d_ff=22, n_layers=2, seed=42)

    # 第 1 轮前向：输入 4 个词，吐出第 5 个词
    prompt_ids = [0, 1, 2, 3]
    next_id = forward_mini_llm(prompt_ids, model, vocab, n_heads=2)

    # 第 2 轮自回归：把新生成的词拼回输入，继续生成第 6 个词
    print("\n自回归接力：把刚生成的词拼到末尾，再次穿过同一套 2 层 Transformer...")
    _ = forward_mini_llm(prompt_ids + [next_id], model, vocab, n_heads=2)

    real_world_8b_param_bill()
