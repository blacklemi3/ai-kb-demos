"""
01_generate_attention_figs.py
为笔记 02_现代LLM核心架构/01_Self-Attention全解.md 生成三张精确数学插图：
  1. assets/01_attn_matrix_walkthrough.png  —— 3×4 手算全过程四联热力图
  2. assets/01_attn_scaling_experiment.png  —— 缩放因子 1/sqrt(d_k) 的方差与梯度实测曲线
  3. assets/01_flash_attention_io.png       —— GPU HBM/SRAM 带宽墙与显存 O(N^2) vs O(N) 对比
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 全局中文字体与清爽科研出版风格
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def fig1_matrix_walkthrough():
    tokens = ["猫 (0)", "追 (1)", "狗 (2)"]
    X = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0, 1.0],
    ])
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

    Q = X @ W_Q
    K = X @ W_K
    S = Q @ K.T
    S_scaled = S / np.sqrt(4.0)
    mask = np.triu(np.ones((3, 3), dtype=bool), k=1)
    S_masked = np.where(mask, -np.inf, S_scaled)
    A = softmax(S_masked, axis=-1)

    cmap_blue = LinearSegmentedColormap.from_list("clean_blue", ["#F8FAFC", "#93C5FD", "#1D4ED8"])
    cmap_teal = LinearSegmentedColormap.from_list("clean_teal", ["#F8FAFC", "#5EEAD4", "#0F766E"])

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), dpi=200)
    fig.suptitle(r"Self-Attention 核心四步数值变换（样例：猫 → 追 → 狗，$d_k = 4$）", fontsize=13, fontweight="bold", y=1.01, color="#0F172A")

    panels = [
        (r"① 原始点积  $Q K^T$", S, cmap_blue, 0, 8.5, False, False),
        (r"② 缩放  $Q K^T / \sqrt{4}$", S_scaled, cmap_blue, 0, 4.5, False, False),
        (r"③ 加因果掩码（右上角 $-\infty$）", S_scaled, cmap_blue, 0, 4.5, True, False),
        ("④ Softmax 权重矩阵 A", A, cmap_teal, 0, 1.0, True, True),
    ]

    for ax, (title, mat, cmap, vmin, vmax, show_mask, is_prob) in zip(axes, panels):
        display_mat = mat.copy()
        if show_mask and not is_prob:
            display_mat = np.where(mask, np.nan, display_mat)

        im = ax.imshow(display_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#1E293B")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(tokens, fontsize=9, color="#334155")
        ax.set_yticklabels(tokens, fontsize=9, color="#334155")
        ax.set_xlabel("被看的词 (Key)", fontsize=8.5, color="#64748B")
        if ax is axes[0]:
            ax.set_ylabel("当前词 (Query)", fontsize=8.5, color="#64748B")

        # 画清晰单元格网格
        for edge in np.arange(-0.5, 3, 1):
            ax.axhline(edge, color="#E2E8F0", linewidth=1.2)
            ax.axvline(edge, color="#E2E8F0", linewidth=1.2)

        for i in range(3):
            for j in range(3):
                if show_mask and mask[i, j]:
                    if is_prob:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F1F5F9", edgecolor="#E2E8F0"))
                        ax.text(j, i, "0.000", ha="center", va="center", fontsize=9.5, color="#94A3B8")
                    else:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#E2E8F0", edgecolor="#CBD5E1"))
                        ax.text(j, i, "-∞", ha="center", va="center", fontsize=11, fontweight="bold", color="#64748B")
                else:
                    val = mat[i, j]
                    txt = f"{val:.3f}" if is_prob else f"{val:.1f}"
                    norm_v = (val - vmin) / (vmax - vmin)
                    txt_color = "#FFFFFF" if norm_v > 0.58 else "#0F172A"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=10, fontweight="bold", color=txt_color)

    plt.tight_layout()
    out = ASSETS_DIR / "01_attn_matrix_walkthrough.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig2_scaling_experiment():
    rng = np.random.default_rng(42)
    dims = [4, 8, 16, 32, 64, 128, 256, 512]
    seq_len = 16
    trials = 400

    var_raw, var_scl = [], []
    grad_raw, grad_scl = [], []

    for d_k in dims:
        vr, vs, gr, gs = [], [], [], []
        for _ in range(trials):
            q = rng.standard_normal(d_k)
            K = rng.standard_normal((seq_len, d_k))
            raw = K @ q
            scl = raw / np.sqrt(d_k)

            vr.append(np.var(raw))
            vs.append(np.var(scl))

            pr = softmax(raw)
            gr.append(np.linalg.norm(np.diag(pr) - np.outer(pr, pr), ord="fro"))
            ps = softmax(scl)
            gs.append(np.linalg.norm(np.diag(ps) - np.outer(ps, ps), ord="fro"))

        var_raw.append(np.mean(vr))
        var_scl.append(np.mean(vs))
        grad_raw.append(np.mean(gr))
        grad_scl.append(np.mean(gs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    fig.suptitle("为什么 Attention 必须除以 √d_k？（实测：q, k ~ N(0, 1)，序列长度 N=16）", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left: Variance growth
    ax1.plot(dims, var_raw, "o-", color="#DC2626", linewidth=2.2, markersize=6, label="未缩放：Var(q·k) ≈ d_k（线性失控）")
    ax1.plot(dims, var_scl, "s-", color="#0F766E", linewidth=2.2, markersize=6, label="除以 √d_k：Var(q·k / √d_k) ≈ 1（恒定）")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(dims)
    ax1.set_xticklabels([str(d) for d in dims])
    ax1.set_xlabel("单头维度 d_k（对数坐标）", fontsize=9.5, color="#334155")
    ax1.set_ylabel("点积得分方差（对数坐标）", fontsize=9.5, color="#334155")
    ax1.set_title("① 点积方差随维度膨胀", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.8)

    # Right: Gradient norm collapse
    ax2.plot(dims, grad_raw, "o-", color="#DC2626", linewidth=2.2, markersize=6, label="未缩放：Softmax 饱和，梯度骤降至 ~0")
    ax2.plot(dims, grad_scl, "s-", color="#0F766E", linewidth=2.2, markersize=6, label="除以 √d_k：梯度全程保持健康")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(dims)
    ax2.set_xticklabels([str(d) for d in dims])
    ax2.set_xlabel("单头维度 d_k（对数坐标）", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Softmax Jacobian 范数（梯度回传强度）", fontsize=9.5, color="#334155")
    ax2.set_title("② 反向传播梯度随维度消失", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.8)
    ax2.annotate(
        "现代模型常见 d_k=128\n不缩放时梯度大幅衰减",
        xy=(128, grad_raw[5]),
        xytext=(90, 0.215),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
        fontsize=8.5,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA"),
    )

    plt.tight_layout()
    out = ASSETS_DIR / "01_attn_scaling_experiment.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig3_flash_attention_io():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=200)
    fig.suptitle("FlashAttention 的本质：绕开 GPU 显存墙（以 H100 为参照）", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left: GPU Memory Hierarchy Bandwidth (H100 approximate reference)
    tiers = ["HBM3 显存\n（容量大 80GB，搬运慢）", "片上 SRAM 缓存\n（容量极小 ~50MB，极快）"]
    bw_tbs = [3.35, 33.0]
    colors = ["#EA580C", "#0F766E"]
    bars = ax1.bar(tiers, bw_tbs, color=colors, width=0.48, edgecolor="#1E293B", linewidth=0.8)
    ax1.set_ylabel("读写带宽 (TB/s)", fontsize=9.5, color="#334155")
    ax1.set_title("① GPU 存储层级带宽差距（约 10 倍）", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 40)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    for bar, v in zip(bars, bw_tbs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f} TB/s", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.annotate(
        "标准 Attention 反复把 N×N 矩阵\n在慢速 HBM 里读来写去",
        xy=(0.24, 2.2),
        xytext=(0.10, 17.5),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.4),
        fontsize=8.5,
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor="#FED7AA"),
    )

    # Right: Intermediate Attention Matrix Memory (batch=1, heads=32, FP16=2B)
    # Standard stores N x N per head: 32 * N^2 * 2 bytes
    # FlashAttention stores only O(N) stats (l, m) + tile buffer: ~32 * N * 128 * 2 bytes (Q,K,V,O linear)
    seq_k = np.array([1, 2, 4, 8, 16, 32])
    N = seq_k * 1024
    std_gb = (32 * (N.astype(np.float64) ** 2) * 2) / (1024 ** 3)
    flash_gb = (32 * N.astype(np.float64) * 128 * 2 * 4) / (1024 ** 3)  # Q,K,V,O linear storage

    ax2.plot(seq_k, std_gb, "o-", color="#DC2626", linewidth=2.3, markersize=6, label="标准 Attention 中间矩阵：O(N²) 显存爆炸")
    ax2.plot(seq_k, flash_gb, "s-", color="#0F766E", linewidth=2.3, markersize=6, label="FlashAttention 分块融合：O(N) 线性显存")
    ax2.set_xticks([1, 4, 8, 16, 32])
    ax2.set_xticklabels(["1K", "4K", "8K", "16K", "32K"])
    ax2.set_xlabel("序列长度 N（32 头，Batch=1，FP16）", fontsize=9.5, color="#334155")
    ax2.set_ylabel("单层注意力峰值显存 (GB)", fontsize=9.5, color="#334155")
    ax2.set_title("② 中间矩阵显存：O(N²) vs O(N)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.8)
    ax2.annotate(
        f"N=32K 时仅单层中间矩阵\n就高达 {std_gb[-1]:.0f} GB（直接 OOM）",
        xy=(32, std_gb[-1]),
        xytext=(10, std_gb[-1] * 0.72),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
        fontsize=8.5,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"),
    )

    plt.tight_layout()
    out = ASSETS_DIR / "01_flash_attention_io.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    fig1_matrix_walkthrough()
    fig2_scaling_experiment()
    fig3_flash_attention_io()
