import math, torch, torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import MaskedLMOutput
from model.base_model import ModelConfigConfig, BaseModelModel, BaseCausalLM
from typing import List, Dict, Optional, Tuple


class DLLMDiffusionModel(BaseCausalLM):
    """
    离散掩码扩散草稿模型
    - 仅使用前 K 个词表 + 1 个 mask 特殊位
    - 加噪：逐步将真实 token 替换为 mask
    - 去噪：迭代预测每个位置的真实 token，高置信保留，低置信保持 mask
    """
    def __init__(self, config):
        super().__init__(config)
        self.K = config.vocab_size - 1  # 最后一个ID为mask token
        self.mask_id = self.K  # mask token 位于词表末尾
        self.max_timestep = config.max_timestep if hasattr(config, "max_timestep") else 200
        
        # 时间步嵌入（正弦位置编码，加到输入隐藏态）
        self.time_embed = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )

    def _timestep_embedding(self, timesteps: torch.Tensor, dim: int):
        """正弦时间步编码"""
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward_diffusion(
        self,
        input_ids: torch.Tensor,
        timestep: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向加噪：将比例为 alpha 的 token 替换为 mask
        返回：加噪后的序列, 掩码位置标记（1=被mask）
        """
        bsz, seq_len = input_ids.shape
        alpha = timestep / self.max_timestep  # 加噪比例
        mask_prob = torch.full((bsz, seq_len), alpha, device=input_ids.device)
        mask = torch.bernoulli(mask_prob).bool()
        
        noisy_ids = input_ids.clone()
        noisy_ids[mask] = self.mask_id
        return noisy_ids, mask

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        扩散去噪前向：输入加噪序列 + 时间步，输出原始token预测
        """
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        
        # 注入时间步嵌入
        t_emb = self._timestep_embedding(timestep, self.config.hidden_size)
        t_emb = self.time_embed(t_emb).unsqueeze(1)  # [bsz, 1, hidden]
        hidden_states = inputs_embeds + t_emb

        # 复用原生 Transformer 主干
        bsz, seq_len, _ = hidden_states.shape
        position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        
        # 构造因果注意力掩码（扩散用双向注意力，此处改为全可见掩码）
        attn_mask = torch.zeros((1, 1, seq_len, seq_len), device=hidden_states.device)
        
        for layer in self.layers:
            hidden_states, _ = layer(
                hidden_states,
                attention_mask=attn_mask,
                position_ids=position_ids,
                past_key_value=None,
                use_cache=False
            )
        
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        # 仅计算前 K 个 token 的损失（mask 位不参与）
        loss = None
        if labels is not None:
            # 仅被mask的位置计算损失
            loss_mask = (input_ids == self.mask_id)
            logits = logits[..., :self.K]  # 只预测前K个有效token
            loss_fct = nn.CrossEntropyLoss(reduction="none")
            loss = loss_fct(logits.view(-1, self.K), labels.view(-1))
            loss = (loss.view(bsz, seq_len) * loss_mask).sum() / (loss_mask.sum() + 1e-8)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate_draft(
        self,
        prefix_ids: torch.Tensor,
        draft_len: int = 512,
        max_steps: int = 30,
        single_conf_threshold: float = 0.5,
        density_threshold: float = 0.35,
        avg_conf_threshold: float = 0.62,
    ) -> List[Dict]:
        """
        扩散采样生成草稿锚点，双阈值停止
        prefix_ids: 上文前缀 token
        返回：锚点列表 [{"pos": 相对位置, "token_id": 前K词表ID, "conf": 置信度}]
        """
        self.eval()
        bsz = prefix_ids.shape[0]
        assert bsz == 1
        device = prefix_ids.device

        # 初始化：下文全为 mask
        draft_seq = torch.full((1, draft_len), self.mask_id, dtype=torch.long, device=device)
        full_seq = torch.cat([prefix_ids, draft_seq], dim=1)
        prefix_len = prefix_ids.shape[1]

        for step in range(max_steps):
            timestep = torch.tensor([max_steps - step], device=device)
            
            # 去噪预测
            outputs = self(full_seq, timestep=timestep)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=-1)  # [1, seq_len, K]
            
            # 仅处理下文区域
            draft_probs = probs[:, prefix_len:, :]
            max_probs, pred_ids = torch.max(draft_probs, dim=-1)
            
            # 高置信位置更新为预测token，低置信保持mask
            confident_mask = max_probs >= single_conf_threshold
            draft_seq[confident_mask.unsqueeze(0)] = pred_ids[confident_mask.unsqueeze(0)]
            full_seq[:, prefix_len:] = draft_seq

            # 统计双阈值
            mask_count = (draft_seq == self.mask_id).sum().item()
            mask_density = mask_count / draft_len
            confident_tokens = draft_seq[draft_seq != self.mask_id]
            avg_conf = max_probs[draft_seq != self.mask_id].mean().item() if len(confident_tokens) > 0 else 0.0

            # 双条件同时满足 → 提前停止迭代
            if mask_density >= density_threshold and avg_conf <= avg_conf_threshold:
                break

        # 整理锚点输出
        anchors = []
        for pos in range(draft_len):
            tid = draft_seq[0, pos].item()
            if tid != self.mask_id:
                conf = max_probs[0, pos].item()
                anchors.append({
                    "pos": pos,
                    "token_id": tid,
                    "conf": conf
                })

        return anchors
