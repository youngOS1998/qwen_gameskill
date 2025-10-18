# 文件名：infer_lora_video.py
import os
import torch
import numpy as np
from peft import PeftModel
from decord import VideoReader
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# 直接使用微调后的完整模型
# base_model = "/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/output_lora"
# 原始基座模型路径（如果需要对比）
base_model = "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
video_path = "/home/byang/Project/Qwen2.5-VL-main/BV1uTG3zhEiH_2_cropped.mp4"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# 1) 直接加载微调后的完整模型
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model,
    torch_dtype=dtype,
    device_map={"": device},
    attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
)
model.eval()

# 2) 加载processor
processor = AutoProcessor.from_pretrained(base_model)

# processor = AutoProcessor.from_pretrained(base_model1)

# 3) 读取视频若干帧（均匀采样）
vr = VideoReader(video_path, num_threads=1)
total = len(vr)
# 采样最多8帧，至少4帧
num = min(max(4, total // max(1, total // 8)), 8)
idx = np.linspace(0, total - 1, num, dtype=int)
video = vr.get_batch(idx).asnumpy()  # (T, H, W, C), uint8

# 4) 组装输入（使用聊天模板，确保视频token与特征对齐）
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video", "video": video},
            {"type": "text", "text": "请观看该游戏片段，并给出专业的战术指导，告诉我们应该怎么打"},
        ],
    }
]
text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text_prompt], videos=[video], return_tensors="pt").to(device, dtype=dtype)

# 5) 生成
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
text = processor.batch_decode(out, skip_special_tokens=True)[0]
print("\n====== 推理输出 ======\n")
print(text)