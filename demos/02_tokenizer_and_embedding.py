"""
02_tokenizer_and_embedding.py
对应笔记：01_数学与学习本质/01_分词与向量空间.md
功能：
1. 30 行从零演示 BPE（Byte-Pair Encoding）高频词对合并过程
2. 演示 Embedding 查表与余弦相似度、语义方向加减（国王 - 男人 + 女人 ≈ 女王）
"""

from collections import Counter
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def demo_bpe():
    print("=" * 60)
    print("第一部分：BPE 分词合并演练（3 轮合并）")
    print("=" * 60)
    # 词频语料（每个词拆成单字符 + 结尾符 </w>）
    vocab = {
        ("l", "o", "w", "</w>"): 5,
        ("l", "o", "w", "e", "r", "</w>"): 2,
        ("n", "e", "w", "e", "s", "t", "</w>"): 6,
        ("w", "i", "d", "e", "s", "t", "</w>"): 3,
    }
    for step in range(1, 5):
        pairs = Counter()
        for word, freq in vocab.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        best_pair, best_freq = pairs.most_common(1)[0]
        merged = best_pair[0] + best_pair[1]
        print(f"第 {step} 轮：最高频相邻对 {best_pair}（出现 {best_freq} 次）→ 合并为 '{merged}'")

        new_vocab = {}
        for word, freq in vocab.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_vocab[tuple(new_word)] = freq
        vocab = new_vocab

    print("\n合并 4 轮后的词切分结果：")
    for w, f in vocab.items():
        print(f"  {list(w)}  (频次 {f})")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def demo_embedding_space():
    print("\n" + "=" * 60)
    print("第二部分：Embedding 查表与语义方向加减")
    print("=" * 60)
    # 3 维语义特征示意：[王室属性, 男性属性, 动物属性]
    table = {
        "国王": np.array([0.95, 0.90, 0.05]),
        "男人": np.array([0.05, 0.92, 0.05]),
        "女人": np.array([0.06, -0.90, 0.05]),
        "女王": np.array([0.94, -0.88, 0.04]),
        "小猫": np.array([0.05, 0.00, 0.96]),
    }

    target = table["国王"] - table["男人"] + table["女人"]
    print(f"国王 - 男人 + 女人 = {target}")
    print("\n与各候选词的余弦相似度：")
    for name, vec in table.items():
        print(f"  vs {name}: {cosine_sim(target, vec):+.4f}")


if __name__ == "__main__":
    demo_bpe()
    demo_embedding_space()
