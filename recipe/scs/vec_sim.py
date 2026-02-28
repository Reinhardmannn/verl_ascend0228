import jieba
import numpy as np
import torch

from sentence_transformers import SentenceTransformer
# device = "cuda" if torch.cuda.is_available() else "cpu"
## 换用npu
device = "npu" if torch.npu.is_available() else "cpu"

import os

model = SentenceTransformer('/mnt/bn/zhuzhanbiao1/xushuyang/rl/text2vec-base-chinese', device=device)

def cosine_similarity_batch(vec_p, vec_q_list):
    vec_p = np.array(vec_p)
    vec_q_list = np.array(vec_q_list)

    # 确保 vec_q_list 是二维，vec_p 是一维
    if vec_q_list.ndim == 1:
        vec_q_list = np.expand_dims(vec_q_list, axis=0)
    if vec_p.ndim != 1:
        vec_p = vec_p.flatten()

    vec_p_norm = vec_p / np.linalg.norm(vec_p)
    vec_q_norm = vec_q_list / np.linalg.norm(vec_q_list, axis=1, keepdims=True)
    return np.dot(vec_q_norm, vec_p_norm)

def compute_similarity_batch(p: str, q_list: list[str]) -> list[float]:
    """
    计算单句 p 与 q_list 中每个句子的相似度，返回相似度列表
    """
    # 检测 GPU
    # 分词（保持模型输入格式一致）
    p = p
    q_list_tokenized = q_list

    # 编码向量
    emb_p = model.encode(p, convert_to_numpy=True, device=device)
    emb_q_list = model.encode(q_list_tokenized, convert_to_numpy=True, device=device, batch_size=64)

    # 批量计算相似度
    similarities = cosine_similarity_batch(emb_p, emb_q_list).tolist()
    return similarities

if __name__ == "__main__":
    p = "卡码拍小哈~这款衬衫是常规版型，现在下单还能享受满15减3的优惠呢😊"
    q_list = [
        "163cm115斤建议拍L码哦~这款是常规版型，还能享满15减3的优惠，很划算呢😊",
        "nihao"
    ]
    scores = compute_similarity_batch(p, q_list)
    print(scores)  # e.g. [0.91, 0.12]