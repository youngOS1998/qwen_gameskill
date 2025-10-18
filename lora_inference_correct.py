import os
import torch
import numpy as np
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from decord import VideoReader
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from safetensors import safe_open

# 基座模型和微调模型路径
base_model_path = "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
finetuned_model_path = "/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/output_lora"
video_path = "/home/byang/Project/Qwen2.5-VL-main/BV1uTG3zhEiH_2_cropped.mp4"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# 1) 加载基座模型
print("1. 加载基座模型...")
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path,
    torch_dtype=dtype,
    device_map={"": device},
    attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
)

# 2) 创建 LoRA 配置（与训练时保持一致）
print("2. 创建 LoRA 配置...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,  # 设为 False 以便加载权重
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
)

# 3) 应用 LoRA 配置
print("3. 应用 LoRA 配置...")
model = get_peft_model(base_model, lora_config)

# 4) 手动加载微调后的 LoRA 权重
print("4. 手动加载 LoRA 权重...")
lora_weights_loaded = 0

# 获取所有 safetensors 文件
safetensors_files = [f for f in os.listdir(finetuned_model_path) if f.endswith('.safetensors')]
safetensors_files.sort()

for filename in safetensors_files:
    filepath = os.path.join(finetuned_model_path, filename)
    print(f"加载权重文件: {filepath}")
    
    with safe_open(filepath, framework="pt", device="cpu") as f:
        # 获取所有键名
        weight_keys = list(f.keys())
        
        # 只处理 LoRA 相关的权重
        for key in weight_keys:
            if "lora_A.default.weight" in key or "lora_B.default.weight" in key:
                # 构建 PEFT 模型中的对应键名
                # 原始键名: model.layers.X.xxx.lora_A.default.weight
                # PEFT 键名: base_model.model.model.layers.X.xxx.lora_A.default.weight
                peft_key = f"base_model.model.{key}"
                
                if peft_key in model.state_dict():
                    # 加载权重
                    weight_tensor = f.get_tensor(key)
                    model.state_dict()[peft_key].copy_(weight_tensor.to(model.state_dict()[peft_key].device, dtype=model.state_dict()[peft_key].dtype))
                    lora_weights_loaded += 1
                    if lora_weights_loaded <= 5:  # 只打印前5个
                        print(f"  加载权重: {peft_key}")

print(f"总共加载了 {lora_weights_loaded} 个 LoRA 权重")

# 5) 设置为推理模式
model.eval()

# 6) 加载processor（使用基座模型的processor，它有chat template）
print("5. 加载 processor...")
processor = AutoProcessor.from_pretrained(base_model_path)

# 7) 读取视频若干帧（均匀采样）
print("6. 读取视频...")
vr = VideoReader(video_path, num_threads=1)
total = len(vr)
# 采样最多8帧，至少4帧
num = min(max(4, total // max(1, total // 8)), 8)
idx = np.linspace(0, total - 1, num, dtype=int)
video = vr.get_batch(idx).asnumpy()  # (T, H, W, C), uint8

# 8) 组装输入（使用聊天模板，确保视频token与特征对齐）
print("7. 组装输入...")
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

# 9) 生成
print("8. 生成回答...")
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
text = processor.batch_decode(out, skip_special_tokens=True)[0]
print("\n====== 推理输出 ======\n")
print(text)
