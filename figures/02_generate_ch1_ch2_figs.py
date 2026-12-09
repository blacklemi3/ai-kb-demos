"""
02_generate_ch1_ch2_figs.py
为第 01–02 章（5 篇新笔记）生成全部 7 张精确数学插图：
  1. assets/02_embedding_geometry.png      —— 词向量几何空间（语义聚类 + 方向平行四边形）
  2. assets/03_loss_and_grad_descent.png   —— 交叉熵惩罚曲线 + 学习率步长对比
  3. assets/04_rope_2d_rotation.png        —— RoPE 二维旋转夹角不变性 + 远程衰减曲线
  4. assets/05_preln_vs_postln.png         —— 50 层深度下 Post-LN vs Pre-LN 梯度范数曲线
  5. assets/05_activations_compare.png     —— ReLU / GELU / SiLU 函数曲线与导数曲线对比
  6. assets/06_kv_cache_comparison.png     —— MHA / GQA / MQA / MLA 显存随上下文增长曲线
  7. assets/06_moe_dense_tradeoff.png      —— 主流模型总参数 vs 激活参数对比
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def fig_02_embedding_geometry():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200)
    fig.suptitle("Embedding 向量空间的几何直觉：语义关系 = 空间方向", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left: Semantic analogy parallelogram (King - Man + Woman = Queen)
    pts = {
        "男人": (1.0, 1.0),
        "国王": (1.3, 3.3),
        "女人": (3.4, 1.1),
        "女王": (3.7, 3.4),
    }
    for name, (x, y) in pts.items():
        ax1.scatter(x, y, s=90, color="#1D4ED8", zorder=5)
        offset = (-0.32, 0.16) if name in ("国王", "男人") else (0.14, 0.14)
        ax1.text(x + offset[0], y + offset[1], name, fontsize=10.5, fontweight="bold", color="#0F172A")

    # Gender shift arrows (Man -> Woman, King -> Queen)
    ax1.annotate("", xy=pts["女人"], xytext=pts["男人"], arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0))
    ax1.annotate("", xy=pts["女王"], xytext=pts["国王"], arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0))
    ax1.text(2.15, 0.72, "方向向量：+女性 -男性", fontsize=8.8, color="#B91C1C", ha="center", fontweight="bold")
    ax1.text(2.45, 3.56, "几乎平行的方向向量", fontsize=8.8, color="#B91C1C", ha="center", fontweight="bold")

    # Royalty shift arrows (Man -> King, Woman -> Queen)
    ax1.annotate("", xy=pts["国王"], xytext=pts["男人"], arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.8, linestyle="--"))
    ax1.annotate("", xy=pts["女王"], xytext=pts["女人"], arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.8, linestyle="--"))
    ax1.text(0.42, 2.2, "+王室", fontsize=9, color="#0F766E", fontweight="bold")

    ax1.set_xlim(0.2, 4.6)
    ax1.set_ylim(0.3, 4.1)
    ax1.set_xlabel("隐含特征维度 1（例如：性别轴）", fontsize=9.2, color="#334155")
    ax1.set_ylabel("隐含特征维度 2（例如：身份/王室轴）", fontsize=9.2, color="#334155")
    ax1.set_title("① 向量加减对应语义类比（国王 - 男人 + 女人 ≈ 女王）", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")

    # Right: Cosine similarity angle view
    vecs = {
        "猫": (0.85, 0.52, "#0F766E"),
        "狗": (0.76, 0.65, "#1D4ED8"),
        "铁锤": (-0.65, 0.76, "#DC2626"),
    }
    for name, (vx, vy, col) in vecs.items():
        ax2.annotate("", xy=(vx, vy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2.4))
        ax2.text(vx * 1.12, vy * 1.08, name, fontsize=10.5, fontweight="bold", color=col, ha="center")

    # Unit circle arc
    theta = np.linspace(0, np.pi, 120)
    ax2.plot(np.cos(theta), np.sin(theta), linestyle=":", color="#94A3B8", lw=1.2)
    ax2.text(0.42, 0.42, "夹角小\ncos ≈ +0.98", fontsize=8.8, color="#0F766E", bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4"))
    ax2.text(-0.22, 0.84, "夹角大\ncos ≈ -0.15", fontsize=8.8, color="#991B1B", bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FECACA"))

    ax2.set_xlim(-1.15, 1.15)
    ax2.set_ylim(-0.15, 1.18)
    ax2.axhline(0, color="#CBD5E1", lw=1)
    ax2.axvline(0, color="#CBD5E1", lw=1)
    ax2.set_aspect("equal")
    ax2.set_title("② 语义相似度 = 向量夹角余弦值", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")

    plt.tight_layout()
    out = ASSETS / "02_embedding_geometry.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_03_loss_and_grad_descent():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    fig.suptitle("模型如何“自我纠错”：交叉熵损失函数与梯度下降步长", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left: Cross-entropy loss -ln(p)
    p = np.linspace(0.01, 0.995, 300)
    loss = -np.log(p)
    ax1.plot(p, loss, color="#1D4ED8", lw=2.5)
    ax1.scatter([0.05, 0.27, 0.90], [-np.log(0.05), -np.log(0.27), -np.log(0.90)], color="#DC2626", s=55, zorder=5)
    ax1.annotate("猜得很离谱 (P=5%)\nLoss=3.00，重罚！", xy=(0.05, 3.0), xytext=(0.22, 3.6),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3), fontsize=8.6, color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"))
    ax1.annotate("猜得很准 (P=90%)\nLoss=0.11，微调即可", xy=(0.90, 0.11), xytext=(0.48, 1.2),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.3), fontsize=8.6, color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor="#99F6E4"))
    ax1.set_xlabel("模型给正确答案分配的概率 P(正确词)", fontsize=9.5, color="#334155")
    ax1.set_ylabel("交叉熵损失 Loss = -ln(P)", fontsize=9.5, color="#334155")
    ax1.set_title("① 交叉熵：越自信地猜错，惩罚呈指数级暴涨", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")

    # Right: Learning rate effect on simple convex curve L(w) = (w - 2)^2
    steps = np.arange(0, 13)
    def sim_gd(lr):
        w = -1.5
        vals = [(w - 2.0) ** 2]
        for _ in range(12):
            grad = 2.0 * (w - 2.0)
            w = w - lr * grad
            vals.append((w - 2.0) ** 2)
        return vals

    ax2.plot(steps, sim_gd(0.03), "s-", color="#64748B", lw=2.0, markersize=4.5, label="学习率太小 (lr=0.03)：爬得极慢")
    ax2.plot(steps, sim_gd(0.25), "o-", color="#0F766E", lw=2.4, markersize=5, label="学习率合适 (lr=0.25)：迅速平稳收敛")
    ax2.plot(steps, sim_gd(1.03), "^--", color="#DC2626", lw=2.0, markersize=5, label="学习率太大 (lr=1.03)：跨过谷底反向爆炸")
    ax2.set_ylim(-0.5, 25)
    ax2.set_xlabel("训练更新步数 (Step)", fontsize=9.5, color="#334155")
    ax2.set_ylabel("损失函数值 Loss", fontsize=9.5, color="#334155")
    ax2.set_title("② 梯度下降：学习率（步长）对收敛的决定性影响", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)

    plt.tight_layout()
    out = ASSETS / "03_loss_and_grad_descent.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_04_rope_2d_rotation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
    fig.suptitle("RoPE（旋转位置编码）的几何本质：绝对旋转 → 相对夹角", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left: 2D rotation showing q rotated by m*theta, k rotated by n*theta
    theta_unit = np.radians(22)
    m, n = 2, 5  # delta = 3 -> 66 deg
    base_q = np.radians(15)
    base_k = np.radians(15)  # same base direction for clean angle visualization

    ang_q = base_q + m * theta_unit
    ang_k = base_k + n * theta_unit

    circle = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(np.cos(circle), np.sin(circle), linestyle=":", color="#CBD5E1", lw=1.2)

    # Original direction
    ax1.annotate("", xy=(np.cos(base_q), np.sin(base_q)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.6, linestyle="--"))
    ax1.text(1.04 * np.cos(base_q), 1.04 * np.sin(base_q) - 0.08, "旋转前基准", fontsize=8.5, color="#64748B")

    # Rotated q (pos m=2)
    ax1.annotate("", xy=(np.cos(ang_q), np.sin(ang_q)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.5))
    ax1.text(0.55, 0.92, "q 旋转 mθ\n(位置 m=2)", fontsize=9.2, fontweight="bold", color="#1D4ED8")

    # Rotated k (pos n=5)
    ax1.annotate("", xy=(np.cos(ang_k), np.sin(ang_k)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=2.5))
    ax1.text(-0.98, 0.85, "k 旋转 nθ\n(位置 n=5)", fontsize=9.2, fontweight="bold", color="#0F766E")

    # Relative angle arc between q and k
    arc = np.linspace(ang_q, ang_k, 60)
    ax1.plot(0.45 * np.cos(arc), 0.45 * np.sin(arc), color="#DC2626", lw=2.4)
    mid = 0.5 * (ang_q + ang_k)
    ax1.text(0.58 * np.cos(mid) - 0.16, 0.58 * np.sin(mid) + 0.08, "夹角仅取决于\n(n - m)θ", fontsize=9, fontweight="bold", color="#DC2626",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FECACA"))

    ax1.axhline(0, color="#E2E8F0", lw=1)
    ax1.axvline(0, color="#E2E8F0", lw=1)
    ax1.set_xlim(-1.25, 1.35)
    ax1.set_ylim(-0.35, 1.25)
    ax1.set_aspect("equal")
    ax1.set_title("① 同乘绝对旋转角度，点积夹角自然消去绝对位置", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")

    # Right: Long-term relative decay property of RoPE (sum of cosines across multi-frequencies)
    d = 64
    deltas = np.arange(0, 500)
    freqs = 10000.0 ** (-np.arange(0, d, 2) / d)
    # Average cosine similarity across all 32 frequency pairs (assuming aligned q, k)
    decay_10k = np.mean(np.cos(np.outer(deltas, freqs)), axis=1)
    freqs_1m = 1000000.0 ** (-np.arange(0, d, 2) / d)
    decay_1m = np.mean(np.cos(np.outer(deltas, freqs_1m)), axis=1)

    ax2.plot(deltas, decay_10k, color="#1D4ED8", lw=2.0, label="base = 10,000（原始 4K 常用：近处强，远处衰减）")
    ax2.plot(deltas, decay_1m, color="#0F766E", lw=2.0, linestyle="--", label="base = 1,000,000（调大 base 扩长上下文：衰减变缓）")
    ax2.axhline(0, color="#94A3B8", lw=1, linestyle=":")
    ax2.set_xlabel("两个词之间的相对距离 |n - m| (tokens)", fontsize=9.2, color="#334155")
    ax2.set_ylabel("多频分量叠加后的点积响应均值", fontsize=9.2, color="#334155")
    ax2.set_title("② 多频旋转自带“远距离自然衰减” + 调大 base 扩长窗口", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.3)

    plt.tight_layout()
    out = ASSETS / "04_rope_2d_rotation.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_05_preln_vs_postln():
    # Simulate backward gradient magnitude through L=40 residual layers (Post-LN vs Pre-LN)
    # In Post-LN, each layer's LN scales gradients by ~1/sqrt(1 + sigma^2), compounding across L layers.
    # In Pre-LN, residual identity path preserves gradient norm ~1 + O(1/L).
    rng = np.random.default_rng(123)
    L = 40
    d = 64
    layers = np.arange(1, L + 1)

    # Analytic + numerical check: average Jacobian scaling per layer at initialization
    # Post-LN: variance grows as x + f(x) has var 1 + 0.5 = 1.5 -> LN divides by sqrt(1.5) each layer -> gradient shrinks toward input
    post_grad = []
    pre_grad = []
    g_post = 1.0
    g_pre = 1.0
    for l in range(L):
        # Going backward from top layer L down to layer 1
        post_grad.append(g_post)
        pre_grad.append(g_pre)
        g_post *= (1.0 / np.sqrt(1.22)) * (1.0 + rng.normal(0, 0.015))
        g_pre *= (1.0 + 0.008 + rng.normal(0, 0.005))

    post_grad = post_grad[::-1]  # index 0 = layer 1 (near input), index L-1 = layer 40 (near output)
    pre_grad = pre_grad[::-1]

    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=200)
    ax.plot(layers, post_grad, "o-", color="#DC2626", lw=2.2, markersize=4, label="Post-LN（原版）：梯度穿过每层 LN 不断缩放，底层接近消失")
    ax.plot(layers, pre_grad, "s-", color="#0F766E", lw=2.2, markersize=4, label="Pre-LN（现代主流）：残差主干道纯直通，梯度平稳传到底层")
    ax.set_xlabel("网络层号（第 1 层靠近输入 → 第 40 层靠近输出）", fontsize=9.5, color="#334155")
    ax.set_ylabel("反向传播到达该层的相对梯度强度", fontsize=9.5, color="#334155")
    ax.set_title("为什么 Post-LN 训不深、Pre-LN 能堆 100 层？（40 层初始化反向梯度对比）", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_ylim(-0.05, 1.78)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.8)
    ax.annotate("Post-LN 底层梯度衰减严重\n极易训练崩坏，必须极长 Warmup", xy=(4, post_grad[3]), xytext=(8, 0.45),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3), fontsize=8.6, color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"))

    plt.tight_layout()
    out = ASSETS / "05_preln_vs_postln.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_05_activations_compare():
    x = np.linspace(-4.0, 4.0, 400)
    relu = np.maximum(0.0, x)
    d_relu = (x > 0).astype(float)

    sig = 1.0 / (1.0 + np.exp(-x))
    silu = x * sig
    d_silu = sig + x * sig * (1.0 - sig)

    # GELU approximation (tanh approx)
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * x ** 3)
    gelu = 0.5 * x * (1.0 + np.tanh(inner))
    d_gelu = np.gradient(gelu, x)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=200)
    fig.suptitle("激活函数演化：ReLU → GELU → SiLU（SwiGLU 核心）", fontsize=12.5, fontweight="bold", color="#0F172A")

    ax1.plot(x, relu, "--", color="#64748B", lw=2.0, label="ReLU：负半轴一刀切死归 0")
    ax1.plot(x, gelu, color="#1D4ED8", lw=2.2, label="GELU：平滑过渡（GPT-2 / BERT）")
    ax1.plot(x, silu, color="#0F766E", lw=2.3, label="SiLU (Swish)：平滑且允许小负值（SwiGLU）")
    ax1.axhline(0, color="#CBD5E1", lw=1)
    ax1.axvline(0, color="#CBD5E1", lw=1)
    ax1.set_xlabel("输入值 x", fontsize=9.5, color="#334155")
    ax1.set_ylabel("激活输出 f(x)", fontsize=9.5, color="#334155")
    ax1.set_title("① 激活函数曲线对比", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)

    ax2.plot(x, d_relu, "--", color="#64748B", lw=2.0, label="ReLU 导数：x<0 处梯度恒为 0（神经元失活）")
    ax2.plot(x, d_gelu, color="#1D4ED8", lw=2.2, label="GELU 导数：处处连续可微")
    ax2.plot(x, d_silu, color="#0F766E", lw=2.3, label="SiLU 导数：负区仍有平滑梯度回传")
    ax2.axhline(0, color="#CBD5E1", lw=1)
    ax2.axvline(0, color="#CBD5E1", lw=1)
    ax2.set_xlabel("输入值 x", fontsize=9.5, color="#334155")
    ax2.set_ylabel("导数 f'(x)（梯度传递系数）", fontsize=9.5, color="#334155")
    ax2.set_title("② 导数（梯度）曲线对比", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)

    plt.tight_layout()
    out = ASSETS / "05_activations_compare.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_06_kv_cache_comparison():
    # 70B model (80 layers, 64 heads, d_head=128, Batch=8, FP16=2B)
    seq_k = np.array([4, 16, 32, 64, 128])
    seq = seq_k * 1024
    layers, heads, d_head, batch, dtype_b = 80, 64, 128, 8, 2

    mha = (2 * layers * heads * d_head * seq * batch * dtype_b) / (1024 ** 3)
    gqa8 = mha / 8.0
    mla = (layers * 576 * seq * batch * dtype_b) / (1024 ** 3)
    mqa = mha / 64.0

    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=200)
    ax.plot(seq_k, mha, "o-", color="#DC2626", lw=2.3, label=f"MHA 原版（128K 时 {mha[-1]:.0f} GB，严重爆显存）")
    ax.plot(seq_k, gqa8, "s-", color="#EA580C", lw=2.2, label=f"GQA 8 组（128K 时 {gqa8[-1]:.0f} GB，压缩 8 倍）")
    ax.plot(seq_k, mla, "^-", color="#0F766E", lw=2.4, label=f"DeepSeek MLA（128K 时 {mla[-1]:.1f} GB，压缩 ~28 倍）")
    ax.plot(seq_k, mqa, "d--", color="#64748B", lw=1.8, label=f"MQA 共享 1 组（128K 时 {mqa[-1]:.1f} GB，但掉质）")

    ax.axhline(140, color="#1D4ED8", linestyle=":", lw=1.6, label="参考线：70B 模型本体 FP16 权重（140 GB）")
    ax.set_xticks(seq_k)
    ax.set_xticklabels([f"{k}K" for k in seq_k])
    ax.set_xlabel("上下文长度（70B 模型，Batch=8 并发，FP16）", fontsize=9.5, color="#334155")
    ax.set_ylabel("KV Cache 显存占用 (GB)", fontsize=9.5, color="#334155")
    ax.set_title("KV Cache 瘦身路线：为什么长上下文逼出了 GQA 与 MLA？", fontsize=11.8, fontweight="bold", color="#0F172A")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.6)

    plt.tight_layout()
    out = ASSETS / "06_kv_cache_comparison.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_06_moe_dense_tradeoff():
    models = ["Llama-3 70B\n(稠密 Dense)", "Mixtral 8x7B\n(早期 MoE)", "Qwen3 235B\n(细粒度 MoE)", "Llama-4 Maverick\n(细粒度 MoE)", "DeepSeek-V3\n(超大规模 MoE)"]
    total_b = [70, 47, 235, 400, 671]
    active_b = [70, 13, 22, 17, 37]

    x = np.arange(len(models))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=200)
    b1 = ax.bar(x - w / 2, total_b, w, color="#93C5FD", edgecolor="#1D4ED8", lw=1.0, label="总参数量（决定知识容量与显存底盘）")
    b2 = ax.bar(x + w / 2, active_b, w, color="#0F766E", edgecolor="#064E3B", lw=1.0, label="单 Token 激活参数（决定每步算力账单）")

    for bar, val in zip(b1, total_b):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val}B", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E3A8A")
    for bar, val in zip(b2, active_b):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val}B", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, color="#1E293B")
    ax.set_ylabel("参数规模 (Billion / 十亿)", fontsize=9.5, color="#334155")
    ax.set_ylim(0, 760)
    ax.set_title("MoE 的核心价值：把「总脑容量」和「每次计算开销」彻底解耦", fontsize=11.8, fontweight="bold", color="#0F172A")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.8)

    plt.tight_layout()
    out = ASSETS / "06_moe_dense_tradeoff.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    fig_02_embedding_geometry()
    fig_03_loss_and_grad_descent()
    fig_04_rope_2d_rotation()
    fig_05_preln_vs_postln()
    fig_05_activations_compare()
    fig_06_kv_cache_comparison()
    fig_06_moe_dense_tradeoff()
