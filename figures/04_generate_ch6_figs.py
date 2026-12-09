"""
04_generate_ch6_figs.py
为第 06 章（广义 AI 与前沿扩展）生成 4 张精准插图：
  1. assets/12_tree_vs_nn_and_cnn.png       —— 树模型阶梯边界 vs 神经网络边界 + 3×3 卷积核边缘响应
  2. assets/13_rl_mcts_and_qval.png         —— Q-Learning 延迟奖励反传曲线 + MCTS UCB 探索/利用曲线
  3. assets/14_ai4science_gnn_speedup.png   —— 分子图消息传递 + AI 科学代理模型相对传统超算提速对比
  4. assets/15_vla_and_world_models.png     —— VLA 端到端控制流 + 像素视频预测 vs JEPA 潜空间世界模型对比
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def fig_12_tree_vs_nn_and_cnn():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=200)
    fig.suptitle("传统 ML 与 CNN 不可替代的底层原因：规则切分表格 + 局部滑窗提边缘", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Left: Axis-aligned decision tree partition on 2D tabular data (income vs overdue)
    xx, yy = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 10, 200))
    # Rule: High risk if overdue >= 4.5 and income <= 6.0, OR overdue >= 7.5
    tree_zone = (((xx >= 4.5) & (yy <= 6.0)) | (xx >= 7.5)).astype(float)
    ax1.contourf(xx, yy, tree_zone, levels=[-0.1, 0.5, 1.1], colors=["#ECFDF5", "#FEF2F2"], alpha=0.85)
    ax1.plot([4.5, 4.5], [0, 6.0], color="#0F766E", lw=2.2)
    ax1.plot([4.5, 7.5], [6.0, 6.0], color="#0F766E", lw=2.2)
    ax1.plot([7.5, 7.5], [6.0, 10.0], color="#0F766E", lw=2.2)

    rng = np.random.default_rng(11)
    safe_x = np.concatenate([rng.uniform(0.5, 4.1, 14), rng.uniform(4.8, 7.1, 8)])
    safe_y = np.concatenate([rng.uniform(0.5, 9.5, 14), rng.uniform(6.4, 9.5, 8)])
    risk_x = np.concatenate([rng.uniform(4.9, 9.5, 12), rng.uniform(7.9, 9.5, 6)])
    risk_y = np.concatenate([rng.uniform(0.5, 5.5, 12), rng.uniform(6.4, 9.5, 6)])
    ax1.scatter(safe_x, safe_y, color="#0F766E", s=42, label="正常样本（低风险区）", zorder=4)
    ax1.scatter(risk_x, risk_y, color="#DC2626", marker="x", s=50, lw=2, label="违约样本（高风险区）", zorder=4)
    ax1.text(2.2, 8.8, "低风险\n(逾期 < 4.5)", fontsize=8.8, fontweight="bold", color="#065F46", ha="center")
    ax1.text(7.2, 2.5, "高风险\n(阶梯状精确切分)", fontsize=8.8, fontweight="bold", color="#991B1B", ha="center")
    ax1.set_xlabel("表格特征 1：历史逾期次数", fontsize=9.2, color="#334155")
    ax1.set_ylabel("表格特征 2：月收入等级", fontsize=9.2, color="#334155")
    ax1.set_title("① XGBoost / 树模型：天生适配表格的轴对齐阶梯边界", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.2)

    # Right: CNN 3x3 edge response heatmap (from demo 10)
    out = np.array([
        [0, 320, 320, 0],
        [0, 320, 320, 0],
        [0, 320, 320, 0],
        [0, 320, 320, 0],
    ], dtype=float)
    cmap = LinearSegmentedColormap.from_list("cnn_edge", ["#F8FAFC", "#60A5FA", "#1D4ED8"])
    ax2.imshow(out, cmap=cmap, vmin=0, vmax=350, aspect="equal")
    for e in np.arange(-0.5, 4, 1):
        ax2.axhline(e, color="#CBD5E1", lw=1.2)
        ax2.axvline(e, color="#CBD5E1", lw=1.2)
    for i in range(4):
        for j in range(4):
            v = int(out[i, j])
            ax2.text(j, i, str(v), ha="center", va="center", fontsize=11, fontweight="bold",
                     color="#FFFFFF" if v > 150 else "#64748B")
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_xticklabels(["列0\n(纯暗)", "列1\n(交界)", "列2\n(交界)", "列3\n(纯亮)"], fontsize=8.6, color="#334155")
    ax2.set_yticklabels(["行0", "行1", "行2", "行3"], fontsize=8.6, color="#334155")
    ax2.set_title("② CNN 3×3 卷积核输出特征图：自动锁死明暗边界", fontsize=9.8, fontweight="bold", color="#1E293B")

    plt.tight_layout()
    out_path = ASSETS / "12_tree_vs_nn_and_cnn.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def fig_13_rl_mcts_and_qval():
    # Run exact Q-learning trace for left subplot
    n_states, n_actions = 5, 2
    Q = np.zeros((n_states, n_actions))
    rng = np.random.default_rng(7)
    hist = [[] for _ in range(4)]
    eps = np.arange(1, 31)

    for _ in eps:
        s = 0
        while s != 4:
            a = int(rng.integers(0, 2)) if rng.random() < 0.2 else int(np.argmax(Q[s]))
            s_next = max(0, s - 1) if a == 0 else min(4, s + 1)
            r = 10.0 if s_next == 4 else -0.1
            target = r + (0.0 if s_next == 4 else 0.9 * np.max(Q[s_next]))
            Q[s, a] += 0.5 * (target - Q[s, a])
            s = s_next
        for k in range(4):
            hist[k].append(Q[k, 1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=200)
    fig.suptitle("强化学习与树搜索直觉：延迟奖励逐格反传 + 探索与利用的平衡", fontsize=12.2, fontweight="bold", color="#0F172A")

    cols = ["#94A3B8", "#3B82F6", "#0D9488", "#047857"]
    names = ["格 0 (起点，最晚学到)", "格 1", "格 2", "格 3 (紧邻终点，最先学到)"]
    for k in range(3, -1, -1):
        ax1.plot(eps, hist[k], lw=2.2, color=cols[k], label=names[k])
    ax1.set_xlabel("训练对局数 (Episode)", fontsize=9.2, color="#334155")
    ax1.set_ylabel("向右走的估值 Q(s, 右)", fontsize=9.2, color="#334155")
    ax1.set_title("① Q-Learning：终点 +10 奖励如何一步步传回起点", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(-0.5, 11.2)
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.2)

    # Right: MCTS UCB bonus curve = c * sqrt(ln(N) / n_i)
    n_visits = np.arange(1, 51)
    N_total = 100
    c = 1.4
    ucb_bonus = c * np.sqrt(np.log(N_total) / n_visits)
    q_good = 0.72 + ucb_bonus
    q_avg = 0.50 + ucb_bonus

    ax2.plot(n_visits, ucb_bonus, "--", color="#EA580C", lw=2.0, label="探索红利项：c·√(ln N / n)（试得越少红利越大）")
    ax2.plot(n_visits, q_good, color="#0F766E", lw=2.3, label="高胜率落子 (胜率 72%) 的总 UCB 得分")
    ax2.plot(n_visits, q_avg, color="#2563EB", lw=2.0, label="中等落子 (胜率 50%) 的总 UCB 得分")
    ax2.set_xlabel("某步落子已被模拟推演的次数 n", fontsize=9.2, color="#334155")
    ax2.set_ylabel("MCTS 选择优先级得分 (UCB)", fontsize=9.2, color="#334155")
    ax2.set_title("② AlphaGo 蒙特卡洛树搜索：冷门招法如何获得试错机会", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.2)

    plt.tight_layout()
    out_path = ASSETS / "13_rl_mcts_and_qval.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def fig_14_ai4science_gnn_speedup():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=200)
    fig.suptitle("科学智能（AI for Science）：图消息传递与千倍级物理求解加速", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Left: 4-atom molecule graph message passing
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 5)
    ax1.axis("off")
    ax1.set_title("① 分子图神经网络（GNN）：邻居原子沿化学键传递特征", fontsize=9.8, fontweight="bold", color="#1E293B")

    coords = [(1.5, 2.5), (3.8, 2.5), (6.2, 2.5), (8.5, 2.5)]
    labels = ["C (0)\n碳", "C (1)\n碳", "O (2)\n强电负性氧", "H (3)\n氢"]
    fills = ["#EFF6FF", "#CCFBF1", "#FEE2E2", "#F8FAFC"]
    edges_col = ["#2563EB", "#0F766E", "#DC2626", "#64748B"]

    # Chemical bonds
    for i in range(3):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        ax1.plot([x1, x2], [y1, y2], color="#475569", lw=3.0, zorder=1)

    for (x, y), lbl, fc, ec in zip(coords, labels, fills, edges_col):
        circ = Circle((x, y), 0.72, facecolor=fc, edgecolor=ec, lw=2.2, zorder=3)
        ax1.add_patch(circ)
        ax1.text(x, y, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=4)

    # Message passing curved arrows into atom 1
    ax1.annotate("", xy=(3.55, 3.30), xytext=(1.75, 3.30),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.35", color="#0F766E", lw=2.0))
    ax1.annotate("", xy=(4.05, 3.30), xytext=(5.95, 3.30),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.35", color="#DC2626", lw=2.0))
    ax1.text(3.8, 4.18, "原子 1 聚合邻居 C(0) 与 O(2) 的消息\n化学环境立刻与原子 0 区分开",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDFA", edgecolor="#99F6E4"))
    ax1.text(5.0, 0.85, "本质同构：GNN 是把 Attention 的交互范围严格限制在物理连接边上",
             ha="center", va="center", fontsize=8.5, color="#475569",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # Right: Log-scale compute speedup (Traditional Physics vs AI Surrogate)
    tasks = ["10 天全球中期\n气象预报", "单个蛋白质\n三维结构解析", "候选新材料\n稳定性初筛"]
    trad_sec = [3600 * 2.0, 3600 * 24 * 60, 3600 * 4.0]  # ~2h supercomputer, ~60d lab/MD, ~4h DFT
    ai_sec = [60.0, 120.0, 0.5]                          # ~1min GraphCast, ~2min AlphaFold, ~0.5s GNN
    x = np.arange(len(tasks))
    w = 0.35

    b1 = ax2.bar(x - w / 2, trad_sec, w, color="#94A3B8", edgecolor="#334155", lw=0.8, label="传统物理数值求解 / 湿实验耗时（秒）")
    b2 = ax2.bar(x + w / 2, ai_sec, w, color="#0F766E", edgecolor="#064E3B", lw=0.8, label="AI 科学模型推理耗时（秒）")
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 3e7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, fontsize=8.8, color="#1E293B")
    ax2.set_ylabel("单次求解耗时 (秒，对数坐标)", fontsize=9.2, color="#334155")
    ax2.set_title("② 数量级跨越：AI 替代耗时物理求解器（对数尺度）", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.1)

    trad_labels = ["~2 小时", "~数月实验", "~4 小时"]
    ai_labels = ["~1 分钟", "~2 分钟", "<1 秒"]
    for bar, txt in zip(b1, trad_labels):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.35, txt, ha="center", va="bottom", fontsize=8.2, color="#334155", fontweight="bold")
    for bar, txt in zip(b2, ai_labels):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.4, txt, ha="center", va="bottom", fontsize=8.2, color="#0F766E", fontweight="bold")

    plt.tight_layout()
    out_path = ASSETS / "14_ai4science_gnn_speedup.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


def fig_15_vla_and_world_models():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=200)
    fig.suptitle("具身智能与世界模型：VLA 端到端控制架构 + 世界模型两条路线之争", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Left: VLA end-to-end robot control diagram
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.2)
    ax1.axis("off")
    ax1.set_title("① VLA（视觉-语言-动作）如何驱动机器人", fontsize=10, fontweight="bold", color="#1E293B")

    vla_boxes = [
        (0.5, 4.75, 4.0, 0.95, "#EFF6FF", "#2563EB", "多视角摄像头画面\n(实时空间状态)"),
        (5.5, 4.75, 4.0, 0.95, "#EFF6FF", "#2563EB", "人类自然语言指令\n“把桌上的杯子放进水槽”"),
        (1.4, 3.15, 7.2, 1.05, "#F0FDFA", "#0F766E", "多模态大模型底座（VLM Backbone）\n统一理解三维语义、物体位置与任务目标"),
        (1.4, 1.55, 7.2, 1.05, "#ECFDF5", "#047857", "动作策略头（Action Head：Action Token / Flow Matching）\n输出未来 1 秒的高频连续关节轨迹块 (50Hz)"),
        (2.0, 0.20, 6.0, 0.85, "#FEF3C7", "#D97706", "底层伺服电机执行 → 物理环境反馈回摄像头闭环"),
    ]
    for x, y, w, h, fc, ec, txt in vla_boxes:
        ax1.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.7))
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", linespacing=1.3)

    ax1.annotate("", xy=(3.5, 4.24), xytext=(2.5, 4.72), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax1.annotate("", xy=(6.5, 4.24), xytext=(7.5, 4.72), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax1.annotate("", xy=(5.0, 2.64), xytext=(5.0, 3.12), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))
    ax1.annotate("", xy=(5.0, 1.09), xytext=(5.0, 1.52), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.8))

    # Right: World Model two schools (Pixel Video Generation vs JEPA Latent Prediction)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6.2)
    ax2.axis("off")
    ax2.set_title("② 世界模型两条路线之争：预测像素 vs 预测抽象状态", fontsize=10, fontweight="bold", color="#1E293B")

    # Top school: Generative Video World Model
    ax2.add_patch(FancyBboxPatch((0.35, 3.30), 9.3, 2.45, boxstyle="round,pad=0.08,rounding_size=0.15",
                                 facecolor="#FFF7ED", edgecolor="#EA580C", lw=1.7))
    ax2.text(5.0, 5.45, "路线 A：生成式视频世界模型（如 Sora / 物理视频模拟）", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#C2410C")
    ax2.text(0.65, 4.95, "• 做法：输入当前画面 + 动作，直接预测下一帧完整像素视频\n"
                         "• 优势：直观可看，海量互联网视频就能直接拿来训练\n"
                         "• 痛点：被迫把大量算力浪费在预测树叶晃动、水面反光等\n"
                         "        与物理决策完全无关的随机像素细节上",
             ha="left", va="top", fontsize=8.3, color="#1E293B", linespacing=1.42)

    # Bottom school: JEPA (Joint Embedding Predictive Architecture)
    ax2.add_patch(FancyBboxPatch((0.35, 0.35), 9.3, 2.45, boxstyle="round,pad=0.08,rounding_size=0.15",
                                 facecolor="#F0FDFA", edgecolor="#0F766E", lw=1.7))
    ax2.text(5.0, 2.50, "路线 B：抽象潜空间预测（如 Yann LeCun 的 JEPA 架构）", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F766E")
    ax2.text(0.65, 2.00, "• 做法：先把画面压成抽象状态向量 s_t，结合动作预测 s_{t+1}\n"
                         "• 优势：主动丢弃无关像素噪声，专注建模物体位置与物理因果\n"
                         "• 痛点：没有像素重建监督，需严防“表示塌缩”（所有画面\n"
                         "        都映射成同一个常量向量），工程落地仍在快速验证期",
             ha="left", va="top", fontsize=8.3, color="#1E293B", linespacing=1.42)

    plt.tight_layout()
    out_path = ASSETS / "15_vla_and_world_models.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    fig_12_tree_vs_nn_and_cnn()
    fig_13_rl_mcts_and_qval()
    fig_14_ai4science_gnn_speedup()
    fig_15_vla_and_world_models()
