import os
import math
import numpy as np
import json
import random
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

# ===================== 配置参数 =====================
DATA_PATH = "../data/pretrain_t2t_mini.jsonl"
OUTPUT_DIR = "../model/"
FULL_VOCAB_SIZE = 6400
RATIO = 0.2  # 筛选比例
BLOCK_AGG = 50  # 每N条json文本合并为一个统计区块
ALPHA = 0.4  # 双目标总权重：u_score(单token质量) vs g_score(全局均匀)
U_BETA = 0.5  # 单token得分内部权重：区块集中度 vs 文档集中度，0.5各占一半
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
EPS = 1e-6

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_merges_from_file(tokenizer_path):
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    merges_raw = data["model"]["merges"]
    merges = [tuple(pair) for pair in merges_raw]
    return merges


def train_full_bbpe() -> Tuple[Tokenizer, Dict[str, int], List[Tuple[str, str]]]:
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=FULL_VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet(),
        min_frequency=2,
        batch_size=10000,
    )

    def text_iterator():
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            sample_ratio = 0.4
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    data = json.loads(raw_line)
                    text = data.get("text", "").strip()
                    if text and random.random() < sample_ratio:
                        yield text
                except json.JSONDecodeError:
                    continue

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)

    vocab = tokenizer.get_vocab()

    tokenizer.save(os.path.join(OUTPUT_DIR, "full_tokenizer.json"))
    
    print(f"[1/5] 完整 BBPE 训练完成，词表大小: {len(vocab)}")
    return tokenizer, vocab, get_merges_from_file(os.path.join(OUTPUT_DIR, "full_tokenizer.json"))


def build_statistics(tokenizer: Tokenizer, vocab: Dict[str, int]) -> Tuple[Dict[int, int], Dict[int, list], Dict[int, int], int]:
    """
    接口完全兼容原实现，返回值不变
    """
    token_doc_count = defaultdict(int)    # token 出现的不同文本条数
    token_block_dist = defaultdict(list)  # token 各区块出现次数，动态变长
    token_total_freq = defaultdict(int)   # token 全局总频次
    count = 0
    block_id = 0

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                data = json.loads(raw_line)
                text = data.get("text", "").strip()
                if not text:
                    continue
            except json.JSONDecodeError:
                continue
            count += 1
            if count % BLOCK_AGG == 0:
                block_id += 1
                count //= BLOCK_AGG

            encoded = tokenizer.encode(text)
            ids = encoded.ids
            unique_ids = set(ids)  

            for tid in unique_ids:
                token_doc_count[tid] += 1

            for tid in ids:
                token_total_freq[tid] += 1

                while len(token_block_dist[tid]) <= block_id:
                    token_block_dist[tid].append(0)
                token_block_dist[tid][block_id] += 1

    total_blocks = max(len(arr) for arr in token_block_dist.values()) if token_block_dist else 0
    for tid in token_block_dist:
        while len(token_block_dist[tid]) < total_blocks:
            token_block_dist[tid].append(0)

    print(f"[2/5] 统计完成 |  区块总数: {total_blocks} | 覆盖token数: {len(token_total_freq)}")
    return token_doc_count, token_block_dist, token_total_freq, total_blocks


def compute_unevenness_scores(
    token_total_freq: Dict[int, int],
    token_doc_count: Dict[int, int],
    token_block_dist: Dict[int, List[int]],
    total_blocks: int
) -> Dict[int, float]:

    # 先计算所有token的原始文档集中度
    doc_raw = {}
    for tid in token_total_freq:
        doc_cnt = token_doc_count.get(tid, 1)
        total = token_total_freq[tid]
        doc_raw[tid] = total / doc_cnt if doc_cnt > 0 else 0.0

    scores = {}
    for tid, dist in token_block_dist.items():

        non_zero = sum(1 for cnt in dist if cnt > 0)
        block_score = - (non_zero / total_blocks)

        # 加权融合
        scores[tid] = U_BETA * block_score + (1 - U_BETA) * doc_raw[tid]

    return scores


def greedy_select(
    uneven_scores: Dict[int, float],
    token_block_dist: Dict[int, List[int]],
    token_total_freq: Dict[int, int],
    vocab: Dict[str, int],
    total_blocks: int
) -> List[int]:
    # ========== 1. 初始化逻辑与原代码完全一致 ==========
    special_ids = set(vocab[t] for t in SPECIAL_TOKENS if t in vocab)
    target_size = int(len(vocab) * RATIO)
    need_select = target_size - len(special_ids)

    if need_select <= 0:
        print("目标词表小于特殊 token 数量，直接返回特殊 token")
        return list(special_ids)

    candidate_ids = [tid for tid in uneven_scores.keys() if tid not in special_ids]
    n_candidates = len(candidate_ids)
    print(f"[3/5] 候选 token 数: {n_candidates}，需选出: {need_select}")

    # ========== 2. 溢出修复：int32存计数，float64做平方运算 ==========
    block_counts = np.zeros((n_candidates, total_blocks), dtype=np.int32)
    for i, tid in enumerate(candidate_ids):
        if tid in token_block_dist:
            block_counts[i] = token_block_dist[tid]

    # 预计算固定统计量，平方运算强制float64防溢出
    sum_ci = block_counts.sum(axis=1).astype(np.float32)
    sum_ci_sq = (block_counts.astype(np.float64) ** 2).sum(axis=1)
    u_scores = np.array([uneven_scores[tid] for tid in candidate_ids], dtype=np.float32)

    # 初始化 block 总和，全程float64保证精度
    block_sums = np.zeros(total_blocks, dtype=np.float64)
    for tid in special_ids:
        if tid in token_block_dist:
            block_sums += np.array(token_block_dist[tid], dtype=np.float64)

    sum_blocks = block_sums.sum()
    sum_sq_blocks = (block_sums ** 2).sum()

    active_indices = np.arange(n_candidates, dtype=np.int32)
    selected_mask = np.zeros(n_candidates, dtype=bool)

    # ========== 3. 贪心主循环：全向量化 ==========
    for step in range(need_select):
        act_idx = active_indices
        act_sum_ci = sum_ci[act_idx]
        act_sum_ci_sq = sum_ci_sq[act_idx]
        act_u = u_scores[act_idx]

        cross = block_counts[act_idx] @ block_sums

        new_sum = sum_blocks + act_sum_ci
        new_sum_sq = sum_sq_blocks + act_sum_ci_sq + 2 * cross

        mean = new_sum / total_blocks
        var = (new_sum_sq / total_blocks) - mean ** 2
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)
        cv = np.where(mean < EPS, 1e9, std / mean)

        total_scores = ALPHA * act_u + (1 - ALPHA) * (-cv)

        best_local_idx = int(np.argmax(total_scores))
        best_global_idx = int(active_indices[best_local_idx])

        selected_mask[best_global_idx] = True
        active_indices = np.delete(active_indices, best_local_idx)

        best_dist = block_counts[best_global_idx]
        block_sums += best_dist
        sum_blocks += sum_ci[best_global_idx]
        sum_sq_blocks += sum_ci_sq[best_global_idx] + 2 * cross[best_local_idx]

        if (step + 1) % 100 == 0:
            print(f"  已选 {step + 1}/{need_select}")

    selected_tids = [candidate_ids[i] for i in np.where(selected_mask)[0]]
    final_result = list(special_ids) + selected_tids

    print(f"[4/5] 贪心筛选完成，最终选中 token 总数: {len(final_result)}")
    return final_result


def build_pruned_tokenizer(
    selected_old_ids: List[int],
    vocab: Dict[str, int],
    merges: List[Tuple[str, str]],
    token_total_freq: Dict[int, int]
) -> Tuple[Tokenizer, int]:
    id_to_str = {v: k for k, v in vocab.items()}
    selected_set = set(selected_old_ids)

    selected_sorted = sorted(selected_old_ids)
    unselected_sorted = sorted([tid for tid in id_to_str.keys() if tid not in selected_set])

    full_old_to_new = {}
    for new_id, old_id in enumerate(selected_sorted):
        full_old_to_new[old_id] = new_id
    for new_id, old_id in enumerate(unselected_sorted, start=len(selected_sorted)):
        full_old_to_new[old_id] = new_id

    full_remapped_vocab = {id_to_str[old_id]: new_id for old_id, new_id in full_old_to_new.items()}
    K = len(selected_sorted)

    print("\n===== ID重映射校验 =====")
    print(f"选中token数量(K): {K}")
    print(f"总词表大小: {len(full_remapped_vocab)}")
    print(f"前K个ID与选中集对齐: {all(full_remapped_vocab[id_to_str[tid]] == i for i, tid in enumerate(selected_sorted))}")
    print("\n特殊Token新ID:")
    for tok in SPECIAL_TOKENS:
        if tok in full_remapped_vocab:
            print(f"  {tok}: {full_remapped_vocab[tok]}")

    full_remapped_tokenizer = Tokenizer(BPE(
        vocab=full_remapped_vocab,
        merges=merges,
    ))
    full_remapped_tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    full_remapped_tokenizer.decoder = ByteLevelDecoder()

    with open(os.path.join(OUTPUT_DIR, "full_remapped_old_to_new.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in full_old_to_new.items()}, f, indent=2, ensure_ascii=False)
    full_remapped_tokenizer.save(os.path.join(OUTPUT_DIR, "full_remapped_tokenizer.json"))

    print(f"\n[5/5] 重映射分词器导出完成，总词表: {len(full_remapped_vocab)}，前K={K}个为选中token")
    return full_remapped_tokenizer, K


def load_full_bbpe() -> Tuple[Tokenizer, Dict[str, int], List[Tuple[str, str]]]:
    tokenizer_path = os.path.join(OUTPUT_DIR, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"完整分词器文件不存在：{tokenizer_path}，请先导出tokenizer.json")
    
    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab = tokenizer.get_vocab()
    merges = get_merges_from_file(tokenizer_path)

    print(f"[1/5] 加载已有完整BBPE，词表大小: {len(vocab)}")
    return tokenizer, vocab, merges


if __name__ == "__main__":
    
    full_tokenizer, full_vocab, full_merges = load_full_bbpe()
    
    token_doc_count, token_block_dist, token_total_freq, total_blocks = build_statistics(full_tokenizer, full_vocab)
    
    # 融合两种不均匀度
    uneven_scores = compute_unevenness_scores(
        token_total_freq, token_doc_count, token_block_dist, total_blocks
    )
    
    selected_ids = greedy_select(uneven_scores, token_block_dist, token_total_freq, full_vocab, total_blocks)
    
    remapped_tokenizer, K = build_pruned_tokenizer(
        selected_ids, full_vocab, full_merges, token_total_freq
    )
    """
    tokenizer_path = os.path.join(OUTPUT_DIR, "full_remapped_tokenizer.json")
    remapped_tokenizer = Tokenizer.from_file(tokenizer_path)
    K = 1280
    """
    # ========== 可视化 ==========
    test_text = ""
    encoded = remapped_tokenizer.encode(test_text)
    all_ids = encoded.ids
    total_tokens = len(all_ids)

    positions = []
    selected_id_list = []
    for idx, tid in enumerate(all_ids):
        if tid < K:
            positions.append(idx)
            selected_id_list.append(tid)

    selected_count = len(selected_id_list)
    selected_ratio = selected_count / total_tokens * 100

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(12, 5))
    plt.scatter(positions, selected_id_list, s=10, alpha=0.7, color='#2563eb', label='选中Token')
    
    plt.title(f'前 K={K} 个选中 Token 在文本中的位置分布', fontsize=13)
    plt.xlabel('Token 位置索引', fontsize=11)
    plt.ylabel(f'选中 Token 的新 ID（0 ~ {K-1}）', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()

    save_img_path = os.path.join(OUTPUT_DIR, "selected_token_distribution.png")
    plt.savefig(save_img_path, dpi=150, bbox_inches='tight')
    plt.close()

    print("\n===== 分布统计结果 =====")
    print(f"测试文本总 Token 数: {total_tokens}")
    print(f"选中 Token 数量: {selected_count}")
    print(f"选中 Token 占比: {selected_ratio:.2f}%")
    print(f"分布图已保存至: {save_img_path}")
    print(f"完整解码还原: {remapped_tokenizer.decode(all_ids)}")