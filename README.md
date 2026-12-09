# 现代 AI 全景知识库 · 配套 Python 数值验证代码仓

> **在线阅读知识库**：https://blacklemi3.github.io/ai-kb/  
> **作者**：`blacklemi`（联系邮箱：`blacklemi@163.com`）  
> **许可协议**：`CC BY-NC-SA 4.0`（须署名 · **禁止商业使用** · 相同方式共享）

本仓库是《现代 AI 全景知识库》的官方配套可运行代码，包含 **13 个极简核心数值验证脚本**（纯 `NumPy`，每个 40~120 行，无封装黑盒）与 **6 个高清数学插图生成脚本**（`Matplotlib`）。

所有脚本的输出结果与知识库正文中的手算数字**逐位一致**，用于亲手改参数验证核心结论（例如：注释掉 `1/sqrt(d_k)` 看 Softmax 梯度瞬间衰减、验证 DeepSeek MLA 矩阵吸收误差 `< 1e-13`、对比 INT4 离群值分组量化等）。

---

## 方式一（强烈推荐）：让 AI 帮你 1 分钟配好环境并运行

如果你本地还没有配置 Python 虚拟环境，或者懒得记命令行，**直接打开你手头的 AI 编程助手（Antigravity / Cursor / Claude Code / Windsurf / Trae 等）**，把本仓库拉到本地后，把下面这段提示词原样发给 AI 即可：

```text
请帮我配置当前仓库的 Python 本地运行环境，并验证脚本都能跑通：
1. 检查本机 Python 版本（需 3.10+），如果缺少请提示或帮我安装；
2. 在当前目录创建虚拟环境 .venv，并安装 requirements.txt 里的依赖（numpy、matplotlib）；
3. 先运行 `python demos/01_self_attention_walkthrough.py` 把输出展示给我看；
4. 再运行 `python run_all.py` 确认全部 13 个脚本都能正常通过；
5. 最后告诉我怎么单独运行任意一个脚本、以及如果想重新生成数学插图该执行哪条命令。
```

> **提示**：如果你平时用网页版 AI（如 ChatGPT / DeepSeek / Claude 网页端），也可以把报错截图或终端报错直接贴给它，让它一步步带着你修环境。

---

## 方式二：手动配置与运行（3 条命令）

需要 **Python 3.10+**，只需安装 `numpy` 和 `matplotlib` 两个基础库（无需 PyTorch、无需 GPU，普通轻薄本 CPU 1 秒跑完）：

```bash
# 1. 克隆仓库并进入目录
git clone https://github.com/blacklemi3/ai-kb-demos.git ai-kb-demos
cd ai-kb-demos

# 2. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# （macOS / Linux 执行：source .venv/bin/activate）

# 3. 安装依赖
pip install -r requirements.txt
```

### 运行单个验证脚本

```bash
# 例如：复现 Self-Attention 3×4 手算与缩放因子梯度实验
python demos/01_self_attention_walkthrough.py

# 例如：复现 70B KV Cache 账单与 DeepSeek MLA 矩阵吸收等价验证
python demos/06_kv_cache_mla_moe.py
```

### 一键运行全部 13 个数值验证脚本

```bash
python run_all.py
```

### 重新生成全部 22 张高清数学插图（输出至 `assets/`）

```bash
python figures/00_generate_history_fig.py
python figures/01_generate_attention_figs.py
python figures/02_generate_ch1_ch2_figs.py
python figures/03_generate_ch3_ch5_figs.py
python figures/04_generate_ch6_figs.py
python figures/05_generate_transformer_fig.py
```

---

## 脚本完整索引

### 1. 核心数值验证脚本（`demos/`）

| 脚本 | 对应知识库章节 | 核心验证内容 |
|---|---|---|
| `00_transformer_block_walkthrough.py` | 02 · Transformer 整机全貌 | 纯 NumPy 2 层现代 Decoder-only 前向数据流、自回归接力与 8B 参数分布账单 |
| `01_self_attention_walkthrough.py` | 02 · Self-Attention 全解 | `3×4` 单头手算、双头拆分、去掉 `1/√d_k` 后的 Softmax 梯度衰减实验 |
| `02_tokenizer_and_embedding.py` | 01 · 分词与向量空间 | BPE 高频字节对合并演练、`国王 - 男人 + 女人 ≈ 女王` 余弦相似度 |
| `03_backprop_walkthrough.py` | 01 · 损失函数与反向传播 | 2 参数网络 12 步前向 Loss → 链式法则求导 → 权重更新全过程 |
| `04_rope_walkthrough.py` | 02 · 位置编码与 RoPE | 证明绝对位置 `(2,5)` 与 `(2000,2003)` 旋转后点积精确相等 + 多频转速 |
| `05_norm_and_swiglu.py` | 02 · Pre-LN/RMSNorm/SwiGLU | LayerNorm vs RMSNorm 数值对比、SwiGLU `2.67d` 参数对齐与门控筛选 |
| `06_kv_cache_mla_moe.py` | 02 · KV Cache/GQA/MLA/MoE | 70B 显存账单、MLA 矩阵吸收误差 `1.78e-14` 等价验证、MoE Top-2 路由 |
| `07_eval_variance_and_dpo_grpo.py` | 03 · 预训练/对齐/推理范式 | 评测集样本量标准误、DPO 隐式奖励差 Loss、GRPO 8 选 3 组内优势 |
| `08_roofline_quant_paged.py` | 04 · 算子、显存墙与量化 | H100 Roofline 算术强度（Prefill vs Decode）、INT4 离群值与分组量化 |
| `09_diffusion_and_rag.py` | 05 · 多模态与 Agent | Flow Matching 5 步线性去噪演示、极简向量余弦检索 RAG Top-2 召回 |
| `10_tree_and_cnn_walkthrough.py` | 06 · XGBoost 与 CNN | 梯度提升树接力修残差、`3×3` 卷积核在 `6×6` 图像上检测垂直边缘 |
| `11_rl_qlearning_walkthrough.py` | 06 · 深度强化学习与搜索 | 5 格走廊 Q-Learning，观察终点 `+10` 延迟奖励逐轮反传回起点 |
| `12_gnn_message_passing.py` | 06 · 科学智能 AI4Science | 4 原子分子图 1 轮消息传递聚合邻居化学特征 |

### 2. 精确数学插图脚本（`figures/`）
- `00_generate_history_fig.py` — AI 70 年范式跃迁图
- `01_generate_attention_figs.py` — Attention 矩阵热力图、缩放梯度曲线、FlashAttention 显存墙
- `02_generate_ch1_ch2_figs.py` — Embedding 几何、交叉熵与学习率、RoPE 旋转、Pre-LN 梯度、激活函数、KV Cache 与 MoE 对比
- `03_generate_ch3_ch5_figs.py` — 工程收敛图、Scaling Law 与评测噪声、GRPO 优势、H100 Roofline、INT4 量化、Diffusion 去噪
- `04_generate_ch6_figs.py` — 树模型与卷积响应、Q-Learning 与 MCTS UCB、GNN 与科学求解提速、VLA 与世界模型路线对比
- `05_generate_transformer_fig.py` — 2017 原版双塔 vs 现代 Decoder-only 演进与整机端到端数据流总图

---

## 推荐动手实验

1. 在 `demos/01_self_attention_walkthrough.py` 中注释掉 `causal_mask`，观察未来词信息如何泄露；
2. 在 `demos/04_rope_walkthrough.py` 中将 `base` 从 `10000` 改为 `1000000`，观察长距离频率变化；
3. 在 `demos/08_roofline_quant_paged.py` 中把 `Batch` 从 `1` 逐步调大到 `256`，观察 H100 算力利用率如何从 `0.3%` 爬升到满载。


---

## 版权与许可协议

**Copyright © 2026 blacklemi (`blacklemi@163.com`)**

本仓库的全部教学代码、插图脚本与文档均采用 **[CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享 4.0）](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)** 协议开源，完整条款见根目录 [`LICENSE`](./LICENSE)：

- **允许**：个人学习、非营利技术交流与团队内部分享；
- **必须署名**：须保留原作者 `blacklemi (blacklemi@163.com)` 及仓库/知识库原始链接；
- **禁止商用**：未经作者书面许可，禁止用于付费课程、付费专栏、商业训练营打包售卖或闭源商业产品。商业授权请联系 `blacklemi@163.com`。
