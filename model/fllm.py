import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from model.base_model import ModelConfigConfig, BaseModelModel, BaseCausalLM

class FullLLMAnchorModel(BaseCausalLM):
    """
    锚点引导补全大模型
    - 完整 6400 词表，前 1280 位与 DLLM 严格对齐
    - 滑动窗口因果注意力，长文本显存可控
    - 生成时自动匹配锚点，命中则直接并入上文
    """
    def __init__(self, config):
        super().__init__(config)
        self.anchor_token_ids = set(range(1280))  # 前1280为锚点候选集

    def _build_sliding_window_mask(self, seq_len: int, past_len: int, window_size: int, device):
        """构造滑动窗口因果注意力掩码"""
        mask = torch.full((seq_len, past_len + seq_len), float("-inf"), device=device)
        for i in range(seq_len):
            curr_pos = past_len + i
            left = max(0, curr_pos - window_size + 1)
            mask[i, left:curr_pos + 1] = 0.0
        return mask.unsqueeze(0).unsqueeze(0)

    @torch.no_grad()
    def generate_with_anchors(
        self,
        prefix_ids: torch.Tensor,
        anchors: List[Dict],
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
        sliding_window: int = 4096,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        锚点引导自回归补全
        prefix_ids: 上文前缀 token
        anchors: DLLM输出的稀疏锚点列表 [{"pos": 相对下文位置, "token_id": int, "conf": float}]
        返回：完整生成序列 + 统计信息
        """
        self.eval()
        bsz = prefix_ids.shape[0]
        assert bsz == 1
        device = prefix_ids.device

        current_ids = prefix_ids.clone()
        past_key_values = None
        anchor_ptr = 0  # 锚点指针
        total_gen = 0
        hit_count = 0
        stats = {
            "total_generated": 0,
            "anchor_hits": 0,
            "anchor_total": len(anchors),
            "anchor_hit_rate": 0.0
        }

        while total_gen < max_new_tokens:
            seq_len = current_ids.shape[1]
            past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0

            # 构造滑动窗口掩码
            attn_mask = self._build_sliding_window_mask(
                seq_len - past_len, past_len, sliding_window, device
            )

            # 前向推理
            outputs = self(
                input_ids=current_ids,
                attention_mask=attn_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = outputs.logits[:, -1, :] / temperature
            past_key_values = outputs["past_key_values"]

            # Top-p 采样
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = 0
            logits[sorted_indices.scatter(1, sorted_indices, remove_mask)] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).squeeze(-1)
            next_id = next_token.item()

            # 锚点对齐判定
            if anchor_ptr < len(anchors):
                next_anchor = anchors[anchor_ptr]
                if total_gen == next_anchor["pos"] and next_id == next_anchor["token_id"]:
                    hit_count += 1
                    anchor_ptr += 1  # 锚点命中，指针后移，直接并入上文

            current_ids = torch.cat([current_ids, next_token.unsqueeze(0)], dim=-1)
            total_gen += 1

            # 终止条件：命中所有锚点 / 遇到EOS / 达到最大长度
            if next_id == self.config.eos_token_id:
                break
            if anchor_ptr >= len(anchors):
                break

        stats["total_generated"] = total_gen
        stats["anchor_hits"] = hit_count
        stats["anchor_hit_rate"] = hit_count / len(anchors) if anchors else 0.0
        return current_ids, stats
