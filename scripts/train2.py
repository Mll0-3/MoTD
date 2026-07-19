import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from model.fllm import FullLLMAnchorModel
from model.base_model import ModelConfig

# 全局配置
K = 1280                  # 锚点词表范围
VOCAB_FULL = 6400         # 完整词表大小
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_DATA_PATH = "./train_texts.txt"
OUTPUT_DIR = "./checkpoints/full_llm_anchor"
os.makedirs(OUTPUT_DIR, exist_ok=True)

class AnchorCompletionDataset(Dataset):
    def __init__(self, text_path, tokenizer, max_len=1024, prefix_ratio=0.4):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.prefix_ratio = prefix_ratio
        with open(text_path, "r", encoding="utf-8") as f:
            self.texts = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        full_ids = enc["input_ids"].squeeze(0)
        seq_len = full_ids.shape[0]

        # 切分上文、下文
        prefix_len = int(seq_len * self.prefix_ratio)
        prefix = full_ids[:prefix_len]
        suffix = full_ids[prefix_len:]

        # 从下文中提取前K词表的token作为锚点（模拟DLLM输出）
        anchor_ids = [tid.item() for tid in suffix if tid.item() < K]
        anchor_ids = anchor_ids[:64]  # 限制锚点数量
        anchor_tensor = torch.tensor(anchor_ids, dtype=torch.long)

        # 分隔符token，复用EOS或自定义分隔符
        sep_id = self.tokenizer.eos_token_id

        # 构造输入序列：上文 + 分隔符 + 锚点序列 + 分隔符 + 完整下文
        input_seq = torch.cat([
            prefix,
            torch.tensor([sep_id]),
            anchor_tensor,
            torch.tensor([sep_id]),
            suffix
        ])

        # 标签：仅下文部分计算损失，前面全部mask
        labels = input_seq.clone()
        prefix_total = prefix_len + 2 + len(anchor_ids)
        labels[:prefix_total] = -100

        # padding对齐
        if len(input_seq) < self.max_len:
            pad_len = self.max_len - len(input_seq)
            input_seq = torch.cat([input_seq, torch.zeros(pad_len, dtype=torch.long)])
            labels = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)])
        else:
            input_seq = input_seq[:self.max_len]
            labels = labels[:self.max_len]

        attention_mask = (input_seq != 0).long()
        return {
            "input_ids": input_seq.long(),
            "labels": labels.long(),
            "attention_mask": attention_mask.long()
        }

def train_full_llm(
    base_model_path=None,
    epochs=2,
    batch_size=4,
    lr=1e-5,
    warmup_ratio=0.1,
    gradient_accumulation_steps=4,
):
    # 初始化模型，加载预训练权重
    config = ModelConfig(
        vocab_size=VOCAB_FULL,
        hidden_size=2048,
        intermediate_size=5632,
        num_hidden_layers=24,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        sliding_window=4096
    )
    model = FullLLMAnchorModel(config).to(DEVICE)

    if base_model_path and os.path.exists(base_model_path):
        model.load_state_dict(torch.load(os.path.join(base_model_path, "pytorch_model.bin")), strict=False)
    model.train()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("../model/full_remapped_tokenizer")

    dataset = AnchorCompletionDataset(TRAIN_DATA_PATH, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(dataloader) * epochs // gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps
    )

    global_step = 0
    for epoch in range(epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs} Full-LLM锚点训练")
        total_loss = 0.0

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, labels=labels)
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

        model.save_pretrained(os.path.join(OUTPUT_DIR, f"epoch_{epoch+1}"))
        print(f"Epoch {epoch+1} 完成，平均损失: {total_loss/len(dataloader):.4f}")

    print("Full-LLM锚点补全训练完成")

if __name__ == "__main__":
    train_full_llm()
