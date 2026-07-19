import time
import torch
from transformers import AutoTokenizer
from model.dllm import DLLMDiffusionModel
from model.fllm import FullLLMAnchorModel

# 路径配置
DLLM_PATH = "./checkpoints/dllm_diffusion/epoch_4"
FULL_LLM_PATH = "./checkpoints/full_llm_anchor/epoch_2"
TOKENIZER_PATH = "../model/full_remapped_tokenizer"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    tokenizer.pad_token = tokenizer.eos_token

    # 测试长文本上文
    prompt = """
    
    
    """

    # ========== 阶段1：DLLM扩散生成草稿锚点 ==========
    print("=" * 60)
    print("[阶段1] DLLM 扩散生成稀疏锚点...")
    dllm = DLLMDiffusionModel.from_pretrained(DLLM_PATH, trust_remote_code=True).to(DEVICE)

    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(DEVICE)
    start = time.time()

    anchors = dllm.generate_draft(
        input_ids,
        draft_len=512,
        max_steps=30,
        single_conf_threshold=0.5,
        density_threshold=0.35,
        avg_conf_threshold=0.62,
    )

    draft_time = time.time() - start
    draft_total_len = 512
    anchor_count = len(anchors)
    mask_ratio = (draft_total_len - anchor_count) / draft_total_len

    print(f"草稿窗口长度: {draft_total_len} token")
    print(f"高置信锚点数量: {anchor_count}")
    print(f"未推理位置占比: {mask_ratio:.2%}")
    print(f"扩散生成耗时: {draft_time:.2f}s")
    print(f"锚点平均置信度: {sum(a['conf'] for a in anchors)/len(anchors):.3f}" if anchors else "无锚点")

    del dllm
    torch.cuda.empty_cache()

    # ========== 阶段2：Full-LLM 锚点引导补全 ==========
    print("\n" + "=" * 60)
    print("[阶段2] Full-LLM 滑动窗口锚点补全...")
    full_llm = FullLLMAnchorModel.from_pretrained(FULL_LLM_PATH, trust_remote_code=True).to(DEVICE)

    start = time.time()
    output_ids, stats = full_llm.generate_with_anchors(
        input_ids,
        anchors,
        max_new_tokens=1024,
        temperature=0.7,
        top_p=0.9,
        sliding_window=4096,
    )
    full_time = time.time() - start

    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    new_tokens = output_ids.shape[1] - input_ids.shape[1]

    print(f"补全生成Token数: {stats['total_generated']}")
    print(f"锚点命中数: {stats['anchor_hits']} / {stats['anchor_total']}")
    print(f"锚点命中率: {stats['anchor_hit_rate']:.2%}")
    print(f"补全耗时: {full_time:.2f}s，速度: {stats['total_generated']/full_time:.1f} token/s")

    # ========== 最终结果输出 ==========
    print("\n" + "=" * 60)
    print("[最终续写结果]")
    print(generated_text)

    # 整体性能统计
    total_time = draft_time + full_time
    total_speed = new_tokens / total_time
    print("\n" + "=" * 60)
    print("[端到端性能统计]")
    print(f"总生成Token数: {new_tokens}")
    print(f"总耗时: {total_time:.2f}s")
    print(f"平均生成速度: {total_speed:.1f} token/s")

if __name__ == "__main__":
    main()
