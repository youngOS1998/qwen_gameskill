#!/usr/bin/env python3
"""
测试DeepSpeed参数分片是否正常工作
"""

import os
import sys
import torch
import deepspeed
import json
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer

def test_deepspeed_sharding():
    """测试DeepSpeed参数分片"""
    
    # 设置环境变量
    os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
    
    print("=" * 60)
    print("DeepSpeed参数分片测试")
    print("=" * 60)
    
    # 检查GPU
    if torch.cuda.is_available():
        print(f"可用GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {memory_total:.2f}GB 总计")
    
    # DeepSpeed配置
    ds_config = {
        "fp16": {"enabled": False},
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            },
            "offload_param": {
                "device": "cpu",
                "pin_memory": True
            },
            "allgather_partitions": True,
            "allgather_bucket_size": 5e7,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e7,
            "contiguous_gradients": True,
            "sub_group_size": 1e8,
            "elastic_checkpoint": True,
            "stage3_max_live_parameters": 1e8,
            "stage3_max_reuse_distance": 1e8,
            "stage3_prefetch_bucket_size": 5e6,
            "stage3_param_persistence_threshold": 1e4,
            "stage3_gather_16bit_weights_on_model_save": True,
            "round_robin_gradients": True
        },
        "gradient_clipping": 1.0,
        "steps_per_print": 10,
        "wall_clock_breakdown": False,
        "memory_breakdown": True
    }
    
    # 保存配置文件
    with open('test_ds_config.json', 'w') as f:
        json.dump(ds_config, f, indent=2)
    
    print("DeepSpeed配置:")
    print(json.dumps(ds_config, indent=2))
    
    # 初始化分布式环境
    deepspeed.init_distributed()
    
    # 加载模型（在CPU上）
    print("\n加载模型到CPU...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        torch_dtype=torch.bfloat16,
        device_map=None  # 不自动移动到GPU
    )
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 使用DeepSpeed初始化模型
    print("\n使用DeepSpeed初始化模型...")
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config='test_ds_config.json'
    )
    
    print("DeepSpeed模型初始化完成")
    
    # 检查GPU内存使用
    print("\nGPU内存使用情况:")
    for i in range(torch.cuda.device_count()):
        memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
        memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
    
    # 测试前向传播
    print("\n测试前向传播...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
    )
    
    # 创建短输入
    text = "Hello, how are you?"
    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    
    # 移动到GPU
    inputs = {k: v.cuda() for k, v in inputs.items()}
    
    try:
        with torch.no_grad():
            outputs = model_engine(**inputs)
        print("前向传播成功")
    except Exception as e:
        print(f"前向传播失败: {e}")
    
    # 最终内存检查
    print("\n最终GPU内存使用情况:")
    for i in range(torch.cuda.device_count()):
        memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
        memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
    
    print("\n测试完成")

if __name__ == "__main__":
    test_deepspeed_sharding()
