"""
09_diffusion_and_rag.py
对应第 05 章：
  - 01_多模态与Diffusion直觉.md
  - 02_RAG、工具调用与Agent闭环.md
"""

import numpy as np


def demo_flow_matching_1d():
    print("=" * 64)
    print("1. Flow Matching / 扩散去噪直觉（从纯噪声逐步还原清晰目标）")
    print("=" * 64)
    # 假设真实清晰图像像素值 x_0 = 8.0，起点随机噪声 x_1 = -2.0
    # 线性插值轨迹：x_t = (1 - t)*x_0 + t*x_1，速度场 v = x_0 - x_1 = +10.0（从噪声指向清晰图）
    x_target = 8.0
    x_noise = -2.0
    v_pred = x_target - x_noise  # 模型学到的去噪方向向量 (+10.0)

    steps = 5
    dt = 1.0 / steps
    x = x_noise
    print(f"  起点 t=1.00 (纯噪声): x = {x:+.2f}")
    for k in range(1, steps + 1):
        t_now = 1.0 - k * dt
        x = x + dt * v_pred
        print(f"  第 {k} 步去噪 t={t_now:.2f}: x = {x:+.2f}")


def demo_rag_retrieval():
    print("\n" + "=" * 64)
    print("2. 极简 RAG 向量召回演示（按余弦相似度挑 Top-2 片段塞进 Prompt）")
    print("=" * 64)
    # 4 维语义空间：[显存/硬件, 位置编码, 强化学习, 前端UI]
    docs = [
        ("文档A: PagedAttention 通过分页消除 KV Cache 显存碎片", np.array([0.95, 0.05, 0.05, 0.00])),
        ("文档B: RoPE 用二维旋转把绝对位置变成相对夹角",         np.array([0.05, 0.96, 0.05, 0.00])),
        ("文档C: GRPO 去掉 Critic 模型，用组内均值得分做优势估计", np.array([0.10, 0.05, 0.95, 0.00])),
        ("文档D: FlashAttention 分块驻留 SRAM 减少 HBM 读写",     np.array([0.92, 0.10, 0.00, 0.00])),
    ]
    query = "怎么解决长上下文推理时显卡爆显存的问题？"
    q_vec = np.array([0.94, 0.12, 0.00, 0.00])

    scored = []
    for text, v in docs:
        sim = float(np.dot(q_vec, v) / (np.linalg.norm(q_vec) * np.linalg.norm(v)))
        scored.append((sim, text))
    scored.sort(reverse=True)

    print(f"  用户提问: {query}\n  向量检索排序结果：")
    for rank, (sim, text) in enumerate(scored, 1):
        mark = "← 召回塞入 Prompt" if rank <= 2 else ""
        print(f"    Top-{rank} (相似度 {sim:.4f}) | {text} {mark}")


if __name__ == "__main__":
    demo_flow_matching_1d()
    demo_rag_retrieval()
