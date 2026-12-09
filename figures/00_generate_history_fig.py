"""
00_generate_history_fig.py
生成 00_AI发展简史与技术版图.md 配套高清全景图：
  assets/00_ai_70yr_history.png —— AI 70 年四次范式跃迁（1956–2026）与“人工规则 vs 通用算力”转移图
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def fig_00_ai_70yr_history():
    fig = plt.figure(figsize=(13.2, 6.9), dpi=200)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.85, 1.0], hspace=0.28)

    # ===== Top Panel: 4 Eras Timeline =====
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.95)
    ax.axis("off")

    ax.text(6.6, 4.68, "人工智能 70 年演进主线（1956–2026）：从“人类写死规则”到“通用算力学习”",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    eras = [
        (0.25, 0.85, 2.85, 3.35, "#F8FAFC", "#64748B",
         "1. 符号主义时代\n(1956–1980s)",
         "核心做法：\n人类手写逻辑规则与知识库\n\n代表事件：\n• 1956 达特茅斯会议\n• 专家系统 / 1997 深蓝\n\n卡壳原因：\n常识穷举不完 → 两次寒冬"),
        (3.50, 0.85, 2.85, 3.35, "#EFF6FF", "#2563EB",
         "2. 统计机器学习\n(1990s–2011)",
         "核心做法：\n从数据学统计概率分布\n\n代表算法：\n• SVM / 决策树 / XGBoost\n• 推荐与搜索排序底座\n\n卡壳原因：\n高度依赖人类手工提特征"),
        (6.75, 0.85, 2.85, 3.35, "#F0FDFA", "#0F766E",
         "3. 深度学习爆发\n(2012–2019)",
         "核心做法：\nGPU+大数据+端到端网络\n\n关键里程碑：\n• 2012 AlexNet 引爆视觉\n• 2016 AlphaGo (深度RL)\n• 2017 Transformer 诞生\n\n突破：特征自动学出来"),
        (10.00, 0.85, 2.95, 3.35, "#ECFDF5", "#047857",
         "4. 基础模型与智能体\n(2020–2026)",
         "核心做法：\n统一大模型 + 规模化涌现\n\n关键里程碑：\n• 2020 GPT-3 / 2022 ChatGPT\n• 2024–26 o1/R1 慢思考 RL\n• 原生多模态 / Agent / 具身\n\n特征：一个底座通吃全任务"),
    ]

    for x, y, w, h, fc, ec, title, body in eras:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                             facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=ec, linespacing=1.25)
        ax.plot([x + 0.18, x + w - 0.18], [y + h - 0.78, y + h - 0.78], color=ec, alpha=0.25, lw=1.2)
        ax.text(x + 0.15, y + h - 0.90, body, ha="left", va="top", fontsize=8.0, color="#1E293B", linespacing=1.28)

    for x1, x2 in [(3.20, 3.42), (6.45, 6.67), (9.70, 9.92)]:
        ax.annotate("", xy=(x2, 2.52), xytext=(x1, 2.52),
                    arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.32", color="#475569", lw=2.2))

    # Bottom axis bar note
    ax.text(6.6, 0.28, "底层规律（The Bitter Lesson 苦涩的教训）：短期靠人类巧思，长期永远是「通用学习方法 × 大规模算力」胜出",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA"))

    # ===== Bottom Panel: Paradigm Shift Curve (Human Hand-Crafted Rules vs Compute-Driven Learning) =====
    ax2 = fig.add_subplot(gs[1])
    x_pos = np.array([1, 2, 3, 4])
    human_rules = np.array([95, 65, 25, 8])
    compute_learn = np.array([5, 35, 75, 92])

    ax2.plot(x_pos, human_rules, "o--", color="#DC2626", lw=2.2, markersize=6, label="依赖人类手工规则 / 特征工程的比重")
    ax2.plot(x_pos, compute_learn, "s-", color="#0F766E", lw=2.5, markersize=6.5, label="依赖通用算法 + 大规模算力与数据自动学习的比重")
    ax2.fill_between(x_pos, compute_learn, alpha=0.12, color="#0F766E")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["符号主义时代\n(1956–1980s)", "统计机器学习\n(1990s–2011)", "深度学习爆发\n(2012–2019)", "基础模型与 RL 时代\n(2020–2026)"], fontsize=9.2, color="#1E293B")
    ax2.set_ylabel("能力来源占比 (%)", fontsize=9.2, color="#334155")
    ax2.set_ylim(-5, 118)
    ax2.set_xlim(0.75, 4.25)
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.8)

    out = ASSETS / "00_ai_70yr_history.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    fig_00_ai_70yr_history()
