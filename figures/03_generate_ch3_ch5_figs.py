"""
03_generate_ch3_ch5_figs.py
为升级后的开篇全景鸟瞰与第 03–05 章生成 6 张精准数学/系统插图：
  1. assets/00_engineering_convergence.png —— 2017–2026 大模型工程收敛演化图（开篇鸟瞰用）
  2. assets/07_scaling_and_variance.png    —— Scaling Law 幂律下降 + 评测集样本量标准误曲线
  3. assets/08_grpo_group_advantage.png    —— GRPO 组内相对优势可视化（8 条推理草稿）
  4. assets/09_gpu_roofline.png            —— H100 Roofline 屋顶线：Prefill vs Decode 瓶颈定位
  5. assets/10_quantization_error.png      —— 离群值与分组 INT4 量化 + 70B 显存压缩对比
  6. assets/11_diffusion_denoising.png     —— Flow Matching / 扩散模型 2D 去噪轨迹演进
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def fig_00_engineering_convergence():
    fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=200)
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(6.4, 5.08, "现代 AI 架构演化：不是“理论最优”，而是十年工程与算力账单筛出的收敛解",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    stages = [
        (0.3, 2.55, 2.5, 1.85, "#EFF6FF", "#2563EB",
         "2017 原版起点",
         "• Encoder + Decoder\n• Post-LN 归一化\n• 正弦绝对位置\n• ReLU + 标准 MHA"),
        (3.4, 2.55, 2.7, 1.85, "#F0FDFA", "#0F766E",
         "2018–2022 路线收敛",
         "• Decoder-only 胜出\n• 单目标通吃全任务\n• 信号密度高 6 倍\n• 涌现上下文学习"),
        (6.7, 2.55, 2.7, 1.85, "#F0FDFA", "#0F766E",
         "2022–2024 工程模板",
         "• Pre-LN + RMSNorm\n• RoPE 旋转位置\n• SwiGLU 门控 FFN\n• GQA 压缩 KV Cache"),
        (10.0, 2.55, 2.5, 1.85, "#ECFDF5", "#047857",
         "2025–2026 前沿形态",
         "• QK-Norm 稳超大训练\n• MLA / 混合稀疏注意\n• 细粒度 MoE 标配\n• RLVR/GRPO 慢思考"),
    ]

    for x, y, w, h, fc, ec, title, body in stages:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                             facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10, fontweight="bold", color=ec)
        ax.text(x + 0.16, y + h - 0.62, body, ha="left", va="top", fontsize=8.6, color="#1E293B", linespacing=1.45)

    # Forward arrows between main stages
    for x1, x2 in [(2.92, 3.28), (6.22, 6.58), (9.52, 9.88)]:
        ax.annotate("", xy=(x2, 3.48), xytext=(x1, 3.48),
                    arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", color="#475569", lw=2.2))

    # Eliminated branches underneath
    pruned = [
        (0.55, 0.45, 2.5, 1.25, "淘汰分支：Encoder-only\n(BERT 掩码预测)\n只监督 15% 词，难做生成"),
        (3.55, 0.45, 2.7, 1.25, "淘汰零件：Post-LN / 绝对位置\n超 12 层梯度崩坏\n无法外推长上下文"),
        (6.75, 0.45, 2.7, 1.25, "淘汰零件：ReLU / MQA / 原版 MHA\n表达力差一档或掉质严重\n长文本显存直接 OOM"),
        (9.95, 0.45, 2.55, 1.25, "淘汰路线：纯稠密硬堆参数\n算力与参数死绑\n同等账单 Loss 输给 MoE"),
    ]
    for x, y, w, h, txt in pruned:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                             facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.3, linestyle="--")
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2, color="#991B1B", linespacing=1.38)
        # Dashed drop arrow from above
        ax.annotate("", xy=(x + w / 2, y + h + 0.08), xytext=(x + w / 2, 2.42),
                    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, linestyle="--"))

    plt.tight_layout()
    out = ASSETS / "00_engineering_convergence.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_07_scaling_and_variance():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    fig.suptitle("训练的确定性与评测的随机性：Scaling Law 幂律 vs 样本量噪声", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Left: Chinchilla-style power law Loss(C) = L_inf + A * C^(-alpha)
    C = np.logspace(18, 25, 80)  # FLOPs from 1e18 to 1e25
    loss = 1.69 + 406.4 * (C ** -0.145) * 0.45
    # Normalize smoothly into realistic LLM cross-entropy range ~3.6 down to ~1.75
    loss = 1.69 + 2.0 * ((C / 1e18) ** -0.22)
    ax1.plot(C, loss, color="#0F766E", lw=2.6, label="预训练 Loss 随算力平滑幂律下降（高度确定）")
    ax1.fill_between(C, loss - 0.03, loss + 0.03, color="#5EEAD4", alpha=0.35, label="同配置换随机种子的极小波动带")
    ax1.set_xscale("log")
    ax1.set_xlabel("预训练总算力投入 (FLOPs，对数坐标)", fontsize=9.2, color="#334155")
    ax1.set_ylabel("验证集交叉熵 Loss", fontsize=9.2, color="#334155")
    ax1.set_title("① 宏观确定性：算力翻倍，Loss 稳定下探", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.4)

    # Right: Benchmark sample size n vs 95% margin (±1.96 * SE at p=0.70)
    ns = np.array([100, 200, 500, 1000, 2500, 5000, 14000])
    margin = 1.96 * np.sqrt(0.7 * 0.3 / ns) * 100.0
    ax2.plot(ns, margin, "o-", color="#DC2626", lw=2.3, markersize=6, label="95% 统计误差界 ±1.96×SE（正确率 70% 时）")
    ax2.axhline(2.0, color="#64748B", linestyle="--", lw=1.4, label="常见发布会宣称的“领先 2 个点”门槛")
    ax2.set_xscale("log")
    ax2.set_xticks(ns)
    ax2.set_xticklabels(["100", "200", "500", "1K", "2.5K", "5K", "14K"])
    ax2.set_xlabel("评测基准题目总数 n（对数坐标）", fontsize=9.2, color="#334155")
    ax2.set_ylabel("单次跑分的统计波动半径 (±百分点)", fontsize=9.2, color="#334155")
    ax2.set_title("② 微观随机性：小基准差 3~5 分纯属抽样噪声", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.4)
    ax2.annotate("仅 200 题时误差高达 ±6.4%\n比多数模型差距还大", xy=(200, margin[1]), xytext=(360, 5.2),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3), fontsize=8.5, color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"))

    plt.tight_layout()
    out = ASSETS / "07_scaling_and_variance.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_08_grpo_group_advantage():
    rewards = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    mean_r = np.mean(rewards)
    std_r = np.std(rewards)
    adv = (rewards - mean_r) / std_r
    labels = [f"草稿 #{i+1}\n({'做对' if r > 0 else '做错'})" for i, r in enumerate(rewards)]
    colors = ["#0F766E" if a > 0 else "#DC2626" for a in adv]

    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=200)
    bars = ax.bar(labels, adv, color=colors, width=0.55, edgecolor="#1E293B", lw=0.8)
    ax.axhline(0, color="#334155", lw=1.2)
    ax.set_ylim(-1.25, 2.35)
    ax.set_ylabel("组内归一化优势 A_i = (r_i - 均值) / 标准差", fontsize=9.5, color="#334155")
    ax.set_title("GRPO 核心机制：同一道题采样 8 条推理草稿，靠组内对比免去 Critic 模型", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")

    for bar, a in zip(bars, adv):
        va = "bottom" if a > 0 else "top"
        dy = 0.06 if a > 0 else -0.07
        ax.text(bar.get_x() + bar.get_width() / 2, a + dy, f"{a:+.2f}", ha="center", va=va,
                fontsize=9.5, fontweight="bold", color="#0F766E" if a > 0 else "#991B1B")

    ax.text(0.02, 0.95, "本组 8 选 3 做对（平均奖励 0.375）：\n• 绿色正优势 (+1.29) → 梯度拉高整条正确推理链概率\n• 红色负优势 (-0.77) → 梯度压低错误草稿的概率",
            transform=ax.transAxes, fontsize=8.8, va="top", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    plt.tight_layout()
    out = ASSETS / "08_grpo_group_advantage.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_09_gpu_roofline():
    # H100 FP16 Tensor Core Roofline: Peak = 989 TFLOPS, BW = 3.35 TB/s, Ridge = 295.2 FLOPs/Byte
    peak = 989.0
    bw = 3.35
    ridge = peak / bw

    ai_grid = np.logspace(-0.2, 3.8, 300)
    roof = np.minimum(peak, ai_grid * bw)

    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=200)
    ax.plot(ai_grid, roof, color="#0F172A", lw=2.8, label="H100 硬件性能屋顶线（斜坡=显存带宽上限，平顶=算力上限）")
    ax.axvline(ridge, color="#94A3B8", linestyle="--", lw=1.3)
    ax.text(ridge * 1.08, 12, f"拐点 ≈ {ridge:.0f} FLOPs/Byte", fontsize=8.8, color="#475569")

    # Plot actual workload points (d=4096 linear layer from demo 08)
    d = 4096
    pts = [
        ("Decode\n(Batch=1)", 1, "#DC2626", (1.6, 12)),
        ("Decode\n(Batch=16)", 16, "#EA580C", (26, 20)),
        ("Decode\n(Batch=128)", 128, "#D97706", (140, 145)),
        ("Prefill\n(2048 词)", 2048, "#0F766E", (1200, 420)),
    ]
    for name, T, col, txt_pos in pts:
        ai = (2.0 * T * d * d) / ((d * d + 2.0 * T * d) * 2.0)
        perf = min(peak, ai * bw)
        ax.scatter(ai, perf, s=95, color=col, zorder=6, edgecolor="#FFFFFF", lw=1.2)
        ax.annotate(f"{name}\n({perf:.0f} TFLOPS)", xy=(ai, perf), xytext=txt_pos,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
                    fontsize=8.6, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=col, alpha=0.95))

    ax.fill_between(ai_grid[ai_grid <= ridge], 1, roof[ai_grid <= ridge], color="#FEE2E2", alpha=0.28)
    ax.fill_between(ai_grid[ai_grid >= ridge], 1, roof[ai_grid >= ridge], color="#CCFBF1", alpha=0.28)
    ax.text(4.5, 420, "左区：显存带宽受限\n(Memory-Bound)\nGPU 算力大部分空转", fontsize=9.2, fontweight="bold", color="#991B1B")
    ax.text(900, 1300, "右区：算力核心吃满 (Compute-Bound)", fontsize=9.2, fontweight="bold", color="#0F766E", ha="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 5000)
    ax.set_ylim(2, 2200)
    ax.set_xlabel("算术强度 Arithmetic Intensity (每搬运 1 字节显存做多少次浮点运算)", fontsize=9.2, color="#334155")
    ax.set_ylabel("实际可达算力 (TFLOPS/s，对数坐标)", fontsize=9.2, color="#334155")
    ax.set_title("GPU 屋顶线模型（Roofline）：一眼看懂为什么 Prefill 吃算力、Decode 卡显存带宽", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.grid(True, which="major", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.6)

    plt.tight_layout()
    out = ASSETS / "09_gpu_roofline.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_10_quantization_error():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=200)
    fig.suptitle("模型量化直觉：分组量化如何抗住离群大数 + 显存压缩收益", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Left: Compare original weights[:7] vs naive INT4 vs group-wise INT4
    w = np.array([0.12, -0.35, 0.48, -0.18, 0.27, -0.44, 0.31, 14.00])
    def q4(arr):
        s = np.max(np.abs(arr)) / 7.0
        return np.clip(np.round(arr / s), -7, 7) * s
    deq_all = q4(w)[:7]
    deq_grp = np.concatenate([q4(w[:4]), q4(w[4:])])[:7]

    idx = np.arange(7)
    ax1.plot(idx, w[:7], "o-", color="#0F172A", lw=2.2, markersize=6, label="原始 FP16 正常权重（第 8 个是离群值 14.0）")
    ax1.plot(idx, deq_all, "x--", color="#DC2626", lw=2.0, markersize=7, label="整层粗暴 INT4：正常权重全被压成 0！")
    ax1.plot(idx, deq_grp, "s-", color="#0F766E", lw=2.0, markersize=5.5, label="分组 INT4：前半组精度几乎无损")
    ax1.set_xticks(idx)
    ax1.set_xticklabels([f"w{i}" for i in idx])
    ax1.set_xlabel("前 7 个正常权重下标", fontsize=9.2, color="#334155")
    ax1.set_ylabel("权重数值", fontsize=9.2, color="#334155")
    ax1.set_title("① 离群大数破坏整层量化 vs 分组量化救场", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.set_ylim(-0.65, 0.95)
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.1)

    # Right: 70B Model VRAM footprint across precisions
    precs = ["FP32\n(4 字节)", "FP16 / BF16\n(2 字节)", "FP8 / INT8\n(1 字节)", "INT4 / FP4\n(0.5 字节)"]
    gb = [280, 140, 70, 35]
    cols = ["#94A3B8", "#1D4ED8", "#0F766E", "#059669"]
    bars = ax2.bar(precs, gb, color=cols, width=0.52, edgecolor="#1E293B", lw=0.8)
    ax2.axhline(80, color="#DC2626", linestyle="--", lw=1.4, label="单张 H100 80GB 显存线")
    ax2.set_ylim(0, 320)
    ax2.set_ylabel("70B 模型本体权重显存 (GB)", fontsize=9.2, color="#334155")
    ax2.set_title("② 量化带来的显存与搬运带宽收益（70B 为例）", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5)
    for bar, v in zip(bars, gb):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 7, f"{v} GB", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    out = ASSETS / "10_quantization_error.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


def fig_11_diffusion_denoising():
    rng = np.random.default_rng(7)
    n_pts = 320
    # Target clean distribution: two crisp concentric rings (like a clean image manifold)
    angles = rng.uniform(0, 2 * np.pi, n_pts)
    radii = np.where(np.arange(n_pts) % 2 == 0, 1.35, 0.65) + rng.normal(0, 0.04, n_pts)
    x0 = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    # Starting pure Gaussian noise x1
    x1 = rng.normal(0, 1.0, (n_pts, 2))

    ts = [1.0, 0.55, 0.28, 0.12, 0.0]
    titles = ["t = 1.00\n纯随机高斯噪声", "t = 0.55\n粗略聚拢", "t = 0.28\n双环轮廓初现", "t = 0.12\n边缘锐化收敛", "t = 0.00\n清晰目标画面"]
    colors = ["#94A3B8", "#60A5FA", "#3B82F6", "#0D9488", "#0F766E"]

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.2), dpi=200)
    fig.suptitle("Diffusion / Flow Matching 的几何直觉：从一团随机雪花沿速度场逐步“雕刻”出清晰结构", fontsize=12, fontweight="bold", y=1.03, color="#0F172A")

    for ax, t, title, col in zip(axes, ts, titles, colors):
        xt = (1.0 - t) * x0 + t * x1
        ax.scatter(xt[:, 0], xt[:, 1], s=10, color=col, alpha=0.8)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    out = ASSETS / "11_diffusion_denoising.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    fig_00_engineering_convergence()
    fig_07_scaling_and_variance()
    fig_08_grpo_group_advantage()
    fig_09_gpu_roofline()
    fig_10_quantization_error()
    fig_11_diffusion_denoising()
