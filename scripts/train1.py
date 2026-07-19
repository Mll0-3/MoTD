import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from model.dllm import DLLMDiffusionModel
from model.base_model import ModelConfig

# 全局配置
K = 1280                  # DLLM有效词表数量
VOCAB_SIZE = K + 1        # 1280有效token + 1个mask
MASK_ID = K               # mask token索引
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_DATA_PATH = "./train_texts.txt"
OUTPUT_DIR = "./checkpoints/dllm_diffusion"
os.makedirs(OUTPUT_DIR, exist_ok=True)

class DiffusionDataset(Dataset):
    def __init__(self, text_path, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        with open(text_path, "r", encoding="utf-8") as f:
            self.texts = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt"
        )
        ids = enc["input_ids"].squeeze(0)
        # 过滤不在前K词表的token，替换为mask（训练时仅关注高频token）
        ids[ids >= K] = MASK_ID
        return ids.long()

def train_dllm(
    epochs=4,
    batch_size=8,
    lr=3e-4,
    warmup_ratio=0.05,
    max_timestep=200,
    gradient_accumulation_steps=2,
):
    # 初始化模型
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=1152,
        intermediate_size=3072,
        num_hidden_layers=24,
        num_attention_heads=18,
        num_key_value_heads=4,
        head_dim=64,
        max_timestep=max_timestep
    )
    model = DLLMDiffusionModel(config).to(DEVICE).train()

    # 分词器需与Full-LLM共用，保证前K词表对齐
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("../model/full_remapped_tokenizer")

    dataset = DiffusionDataset(TRAIN_DATA_PATH, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(dataloader) * epochs // gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps
    )

    global_step = 0
    for epoch in range(epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs} DLLM扩散训练")
        total_loss = 0.0

        for step, batch in enumerate(pbar):
            clean_ids = batch.to(DEVICE)
            bsz = clean_ids.shape[0]

            # 随机采样时间步
            t = torch.randint(0, max_timestep, (bsz,), device=DEVICE)

            # 前向加噪
            noisy_ids, mask = model.forward_diffusion(clean_ids, t[0].item())

            # 扩散去噪预测
            outputs = model(noisy_ids, timestep=t, labels=clean_ids)
            loss = outputs["loss"] / gradient_accumulation_steps
            loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            total_loss += loss.item() * gradient_accumulation_steps
            pbar.set_postfix({"loss": f"{total_loss/(step+1):.4f}"})

        # 每个epoch保存
        model.save_pretrained(os.path.join(OUTPUT_DIR, f"epoch_{epoch+1}"))
        print(f"Epoch {epoch+1} 完成，平均损失: {total_loss/len(dataloader):.4f}")

    print("DLLM扩散模型训练完成")

if __name__ == "__main__":
    train_dllm()
