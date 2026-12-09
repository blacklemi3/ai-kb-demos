"""
05_generate_transformer_fig.py
生成高清架构总图：assets/00_transformer_architecture.png
左栏：2017 原版 Encoder-Decoder vs 现代主流 Decoder-only 演进对照
右栏：现代 Decoder-only Transformer 整机端到端数据流与张量形状追踪
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(r"F:\Codex工作区\资料与申报\大模型技术分析\LLM知识库\assets\00_transformer_architecture.png")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, sub="", fc="#F8FAFC", ec="#334155", tc="#0F172A",
        sc="#475569", lw=1.4, fs=10.2, sfs=8.2, r=8, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, color=tc, fontsize=fs,
                fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, color=sc, fontsize=sfs,
                ha="center", va="center", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, color=tc, fontsize=fs,
                fontweight="bold", ha="center", va="center", zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)


def ortho_bypass(ax, x_start, y_start, x_rail, y_end, x_end, color="#D97706", lw=1.6, ls="--"):
    """绘制完全绕开正文框的直角虚线旁路（残差高速路 / 自回归回环）。"""
    ax.plot([x_start, x_rail, x_rail], [y_start, y_start, y_end],
            color=color, linewidth=lw, linestyle=ls, zorder=4)
    arrow(ax, x_rail, y_end, x_end, y_end, color=color, lw=lw, ls=ls)


def main():
    fig = plt.figure(figsize=(14.8, 9.4), dpi=180, facecolor="#FFFFFF")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96], facecolor="#FFFFFF")
    ax.set_xlim(0, 1480)
    ax.set_ylim(0, 940)
    ax.axis("off")

    # 总标题
    ax.text(740, 908, "Transformer 整机架构全貌：从 2017 原版到现代 Decoder-only 大模型",
            fontsize=16.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(740, 874, "本质极简：文本查表变数组 -> 反复经过 L 个相同积木块（横向交流 + 纵向思考）-> 映射回词表猜下一个词",
            fontsize=10.5, color="#475569", ha="center", va="center")

    # =========================================================================
    # 左栏：2017 原版 vs 现代 Decoder-only（x: 26 ~ 622）
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (26, 30), 596, 814,
        boxstyle="round,pad=0,rounding_size=14",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1
    ))
    ax.text(324, 816, "左：为什么今天的大模型只保留了「右半边」？",
            fontsize=12.4, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=3)

    # 2017 原版双塔框
    ax.add_patch(FancyBboxPatch(
        (50, 444), 548, 344,
        boxstyle="round,pad=0,rounding_size=12",
        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2, zorder=2
    ))
    ax.text(324, 766, "2017 原版 Transformer（为机器翻译设计的双塔架构）",
            fontsize=10.6, fontweight="bold", color="#334155", ha="center", va="center", zorder=4)

    # Encoder 塔
    ax.add_patch(FancyBboxPatch(
        (72, 476), 226, 260,
        boxstyle="round,pad=0,rounding_size=10",
        facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.2, ls="--", zorder=3
    ))
    ax.text(185, 712, "Encoder 编码器（6 层）", fontsize=9.8, fontweight="bold", color="#991B1B", ha="center", zorder=4)
    box(ax, 90, 632, 190, 56, "双向 Self-Attention", "整句左右互看（读原文）", fc="#FFFFFF", ec="#F87171", tc="#7F1D1D", fs=9.5, sfs=7.8)
    box(ax, 90, 554, 190, 56, "ReLU FFN + Post-LN", "逐词特征变换", fc="#FFFFFF", ec="#F87171", tc="#7F1D1D", fs=9.5, sfs=7.8)
    ax.text(185, 504, "后来分支为 BERT 路线\n（擅长理解/抽取，不擅生成）", fontsize=8.2, color="#B91C1C", ha="center", va="center", zorder=4)
    arrow(ax, 185, 632, 185, 610, color="#DC2626", lw=1.2)

    # Decoder 塔
    ax.add_patch(FancyBboxPatch(
        (350, 476), 226, 260,
        boxstyle="round,pad=0,rounding_size=10",
        facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=1.3, zorder=3
    ))
    ax.text(463, 712, "Decoder 解码器（6 层）", fontsize=9.8, fontweight="bold", color="#065F46", ha="center", zorder=4)
    box(ax, 368, 640, 190, 48, "因果 Self-Attention", "只看前面（防偷看未来）", fc="#FFFFFF", ec="#34D399", tc="#064E3B", fs=9.2, sfs=7.6)
    box(ax, 368, 574, 190, 48, "Cross-Attention", "回头查 Encoder 的原文", fc="#FEF3C7", ec="#F59E0B", tc="#92400E", fs=9.2, sfs=7.6)
    box(ax, 368, 508, 190, 48, "ReLU FFN + Post-LN", "逐词特征变换", fc="#FFFFFF", ec="#34D399", tc="#064E3B", fs=9.2, sfs=7.6)

    # Cross-Attention 连线
    arrow(ax, 298, 598, 368, 598, color="#D97706", lw=1.6, ls="--")
    ax.text(333, 618, "跨塔查表", fontsize=7.8, color="#B45309", ha="center", zorder=5)

    # 演进箭头
    arrow(ax, 324, 444, 324, 396, color="#0F766E", lw=2.4)
    ax.text(452, 420, "砍掉 Encoder 与 Cross-Attention\n全部任务统一成「续写下一个词」",
            fontsize=8.6, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=5)

    # 现代 Decoder-only 升级对照表
    ax.add_patch(FancyBboxPatch(
        (50, 54), 548, 336,
        boxstyle="round,pad=0,rounding_size=12",
        facecolor="#FFFFFF", edgecolor="#0F766E", linewidth=1.4, zorder=2
    ))
    ax.text(324, 366, "2024–2026 现代 LLM：单塔 Decoder-only 零件升级清单",
            fontsize=10.5, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=4)

    upgrades = [
        ("位置信息", "正弦绝对相加", "RoPE 旋转位置编码（02 篇）"),
        ("归一化位置", "Post-LN（难超 12 层）", "Pre-LN + RMSNorm（03 篇）"),
        ("前馈网络", "ReLU 2 矩阵（4d）", "SwiGLU（2.67d） / MoE"),
        ("注意力显存", "标准 MHA（KV 爆仓）", "GQA / DeepSeek MLA（04 篇）"),
        ("堆叠深度", "Encoder 6 + Decoder 6", "纯 Decoder 堆 32 ~ 128 层"),
    ]
    uy = 316
    ax.text(74, 338, "模块", fontsize=8.6, fontweight="bold", color="#64748B", zorder=4)
    ax.text(184, 338, "2017 原版", fontsize=8.6, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(362, 338, "现代幸存者方案", fontsize=8.6, fontweight="bold", color="#0F766E", zorder=4)
    ax.plot([68, 580], [329, 329], color="#E2E8F0", lw=1.0, zorder=3)

    for col1, col2, col3 in upgrades:
        ax.text(74, uy - 12, col1, fontsize=9.0, fontweight="bold", color="#1E293B", va="center", zorder=4)
        ax.text(184, uy - 12, col2, fontsize=8.5, color="#64748B", va="center", zorder=4)
        ax.text(362, uy - 12, col3, fontsize=8.6, fontweight="bold", color="#0F766E", va="center", zorder=4)
        ax.plot([68, 580], [uy - 34, uy - 34], color="#F1F5F9", lw=0.9, zorder=3)
        uy -= 49

    ax.text(324, 74, "核心结论：整个大模型 = 1 个输入查表 + L 个相同积木块 + 1 个输出分类头",
            fontsize=8.6, fontweight="bold", color="#334155", ha="center", va="center", zorder=4)

    # =========================================================================
    # 右栏：现代 Decoder-only 整机端到端数据流（x: 648 ~ 1454）
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (648, 30), 806, 814,
        boxstyle="round,pad=0,rounding_size=14",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1
    ))
    ax.text(1051, 816, "右：一句话穿过整台现代 Transformer 的完整数据流（追踪数组形状）",
            fontsize=12.4, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=3)

    cx = 796
    bw = 440
    mid = cx + bw / 2  # 1016

    # 1. Input -> Embedding
    box(ax, cx, 734, bw, 52, "1. 分词 + Embedding 查表",
        "输入 [\"中国\",\"的\",\"首都\",\"是\"] -> Token IDs [N] -> 数组 X [N, d]",
        fc="#EFF6FF", ec="#3B82F6", tc="#1E3A8A", sc="#1D4ED8", fs=10.0, sfs=8.2)
    arrow(ax, mid, 734, mid, 700, color="#334155", lw=1.7)

    # 2. Transformer Block x L 外框（x: 678 ~ 1350）
    ax.add_patch(FancyBboxPatch(
        (678, 224), 674, 474,
        boxstyle="round,pad=0,rounding_size=14",
        facecolor="#FFFFFF", edgecolor="#0F766E", linewidth=1.8, zorder=2
    ))
    ax.text(702, 676, "× L 层完全相同的 Transformer Block（Llama-3 8B 堆 32 层 · 70B 堆 80 层）",
            fontsize=9.5, fontweight="bold", color="#0F766E", ha="left", va="center", zorder=4)

    # 子层 1：RMSNorm -> Causal Attention -> + Residual 1
    # 进入点（y = 656）
    arrow(ax, mid, 662, mid, 646, color="#334155", lw=1.4)
    box(ax, cx, 602, bw, 44, "2a. Pre-LN：RMSNorm", "把每个词向量拉回稳定尺度  [N, d]",
        fc="#F8FAFC", ec="#94A3B8", tc="#1E293B", fs=9.6, sfs=8.0)
    arrow(ax, mid, 602, mid, 582, color="#334155", lw=1.4)

    box(ax, cx, 522, bw, 60, "2b. 因果多头注意力（RoPE + GQA / MLA）",
        "【横向交流 Token Mixing】每个词往前找线索，融合上下文  [N, d]",
        fc="#ECFDF5", ec="#10B981", tc="#065F46", sc="#047857", fs=9.8, sfs=8.0)
    arrow(ax, mid, 522, mid, 500, color="#334155", lw=1.4)

    box(ax, cx + 65, 468, bw - 130, 32, "+ 残差相加（x = x + AttnOut）",
        fc="#FFFBEB", ec="#D97706", tc="#92400E", fs=9.0, r=14)
    # 左侧直角残差高速路 1（完全绕开盒子，沿 x = 758 走线）
    ortho_bypass(ax, mid, 656, 758, 484, cx + 65, color="#D97706", lw=1.6, ls="--")
    ax.text(718, 568, "残差\n高速路\n(x + Δ)", fontsize=8.4, fontweight="bold", color="#B45309",
            ha="center", va="center", zorder=5)

    arrow(ax, mid, 468, mid, 442, color="#334155", lw=1.4)

    # 子层 2：RMSNorm -> SwiGLU FFN / MoE -> + Residual 2
    box(ax, cx, 398, bw, 44, "2c. Pre-LN：RMSNorm", "进入前馈网络前再次稳住数值  [N, d]",
        fc="#F8FAFC", ec="#94A3B8", tc="#1E293B", fs=9.6, sfs=8.0)
    arrow(ax, mid, 398, mid, 378, color="#334155", lw=1.4)

    box(ax, cx, 318, bw, 60, "2d. 前馈网络 FFN（SwiGLU 或 MoE 专家）",
        "【纵向思考 Channel Mixing】占约 70% 参数，各词独立检索记忆  [N, d]",
        fc="#EFF6FF", ec="#3B82F6", tc="#1E3A8A", sc="#1D4ED8", fs=9.8, sfs=8.0)
    arrow(ax, mid, 318, mid, 294, color="#334155", lw=1.4)

    box(ax, cx + 30, 262, bw - 60, 32, "+ 残差相加（x = x + FFNOut）  形状保持 [N, d]",
        fc="#FFFBEB", ec="#D97706", tc="#92400E", fs=8.8, r=14)
    # 左侧直角残差高速路 2（沿 x = 758 走线）
    ortho_bypass(ax, mid, 454, 758, 278, cx + 30, color="#D97706", lw=1.6, ls="--")
    ax.text(718, 364, "残差\n高速路\n(x + Δ)", fontsize=8.4, fontweight="bold", color="#B45309",
            ha="center", va="center", zorder=5)

    # Block 右侧功能标注（位于 Block 内部空白区 x=1292，绝不和右外侧回环冲突）
    ax.text(1292, 552, "词间通信\n（查上下文）", fontsize=8.6, fontweight="bold", color="#047857",
            ha="center", va="center", zorder=4)
    ax.text(1292, 348, "词内加工\n（调参数记忆）", fontsize=8.6, fontweight="bold", color="#1D4ED8",
            ha="center", va="center", zorder=4)

    ax.text(1016, 240, "走出第 L 层后，每个词向量都已融合完整上文与参数记忆",
            fontsize=8.2, color="#64748B", ha="center", va="center", zorder=4)

    arrow(ax, mid, 224, mid, 196, color="#334155", lw=1.7)

    # 3. Final Norm + LM Head
    box(ax, cx, 142, bw, 54, "3. Final RMSNorm + LM Head 线性投影",
        "把向量映射到词表维度 V（如 128,256） ->  Logits [N, V]",
        fc="#F5F3FF", ec="#7C3AED", tc="#4C1D95", sc="#5B21B6", fs=9.8, sfs=8.2)
    arrow(ax, mid, 142, mid, 114, color="#334155", lw=1.7)

    # 4. Softmax & Sample
    box(ax, cx, 52, bw, 62, "4. 取最后一行做 Softmax -> 采样下一个词「北京」",
        "把「北京」拼回输入末尾，开启下一轮自回归循环（Decode 复用 KV Cache）",
        fc="#FEF3C7", ec="#D97706", tc="#92400E", sc="#B45309", fs=9.8, sfs=8.0)

    # 右外侧直角自回归回环（沿 x = 1384 走线，完全在绿色 Block 右侧之外！）
    ortho_bypass(ax, cx + bw, 83, 1384, 760, cx + bw, color="#D97706", lw=1.8, ls="--")
    ax.text(1418, 422, "自\n回\n归\n循\n环\n逐\n词\n生\n成", fontsize=9.2, fontweight="bold",
            color="#B45309", ha="center", va="center", zorder=5)

    fig.savefig(OUT, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
