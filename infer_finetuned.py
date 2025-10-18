import os
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Tuple

from decord import VideoReader
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


def detect_lora_dir(model_dir: str) -> bool:
    adapter_cfg = Path(model_dir) / "adapter_config.json"
    adapter_model = Path(model_dir) / "adapter_model.safetensors"
    return adapter_cfg.exists() and adapter_model.exists()


def load_model_and_processor(
    base_model: str,
    lora_dir: str | None,
    processor_src_override: str | None,
    device: str,
    dtype: torch.dtype,
) -> Tuple[Qwen2_5_VLForConditionalGeneration, AutoProcessor]:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map={"": device},
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
    )
    if lora_dir and detect_lora_dir(lora_dir):
        model = PeftModel.from_pretrained(model, lora_dir)
    model.eval()

    # 处理器加载顺序：显式参数 -> LoRA 目录 -> 基座 -> 官方模型ID
    if processor_src_override:
        try:
            processor = AutoProcessor.from_pretrained(processor_src_override)
            return model, processor
        except Exception:
            pass
    candidate_sources = []
    if lora_dir and Path(lora_dir).exists():
        candidate_sources.append(lora_dir)
    candidate_sources.append(base_model)
    candidate_sources.append("Qwen/Qwen2.5-VL-7B-Instruct")
    last_error = None
    for src in candidate_sources:
        try:
            processor = AutoProcessor.from_pretrained(src)
            return model, processor
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f"无法加载处理器，请检查参数。最后错误：{last_error}")
    return model, processor


def sample_video_frames(video_path: str, max_frames: int = 8, min_frames: int = 4) -> np.ndarray:
    vr = VideoReader(video_path, num_threads=1)
    total = len(vr)
    if total <= 0:
        raise ValueError(f"Empty video or cannot read frames: {video_path}")
    num = min(max(min_frames, total // max(1, total // max_frames)), max_frames)
    idx = np.linspace(0, total - 1, num, dtype=int)
    video = vr.get_batch(idx).asnumpy()
    return video


def build_inputs(processor: AutoProcessor, video: np.ndarray, prompt: str, device: str, dtype: torch.dtype):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], videos=[video], return_tensors="pt").to(device, dtype=dtype)
    return inputs


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL 微调模型推理验证脚本")
    parser.add_argument("--base_model", type=str, required=True, help="基座模型路径或HF名称；若已合并整模型可指向该目录")
    parser.add_argument("--lora_dir", type=str, default=None, help="LoRA目录（含adapter_config.json）；无则留空")
    parser.add_argument("--video", type=str, required=True, help="视频路径")
    parser.add_argument("--processor", type=str, default=None, help="处理器来源（可与模型不同）")
    parser.add_argument("--prompt", type=str, default="请观看该游戏片段，并给出专业的游戏解说与分析。")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # 如果用户把整模型目录同时传给 base_model 和 lora_dir，我们优先当整模型使用
    if args.lora_dir and not detect_lora_dir(args.lora_dir):
        # 不是 LoRA 目录，则视为无 LoRA
        args.lora_dir = None

    model, processor = load_model_and_processor(
        base_model=args.base_model,
        lora_dir=args.lora_dir,
        processor_src_override=args.processor,
        device=device,
        dtype=dtype,
    )

    video = sample_video_frames(args.video)
    inputs = build_inputs(processor, video, args.prompt, device, dtype)

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=args.do_sample)
    text = processor.batch_decode(out, skip_special_tokens=True)[0]
    print("\n====== 推理输出 ======\n")
    print(text)


if __name__ == "__main__":
    main()


