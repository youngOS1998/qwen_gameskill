#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 推理配置文件
在这里可以修改各种推理参数
"""

# 模型配置
MODEL_CONFIG = {
    # 模型路径 - 可以是本地路径或Hugging Face模型名称
    "model_path": "Qwen/Qwen2.5-VL-7B-Instruct",
    
    # 设备配置
    "device": "auto",  # "auto", "cuda", "cpu"
    
    # 数据类型
    "torch_dtype": "auto",  # "auto", "bfloat16", "float16", "float32"
    
    # 是否使用Flash Attention (推荐开启，可以节省显存和加速)
    "use_flash_attention": True,
    
    # 是否信任远程代码
    "trust_remote_code": True,
}

# 生成配置
GENERATION_CONFIG = {
    # 最大生成token数
    "max_new_tokens": 512,
    
    # 是否使用采样
    "do_sample": False,
    
    # 温度参数 (当do_sample=True时使用)
    "temperature": 0.7,
    
    # Top-p参数 (当do_sample=True时使用)
    "top_p": 0.9,
    
    # Top-k参数 (当do_sample=True时使用)
    "top_k": 50,
    
    # 重复惩罚
    "repetition_penalty": 1.1,
}

# 视觉处理配置
VISION_CONFIG = {
    # 图像配置
    "image": {
        "max_pixels": 16384 * 28 * 28,  # 最大像素数
        "min_pixels": 4 * 28 * 28,      # 最小像素数
    },
    
    # 视频配置
    "video": {
        "max_pixels": 256 * 28 * 28,    # 最大像素数
        "min_pixels": 4 * 28 * 28,      # 最小像素数
        "max_frames": 8,                # 最大帧数
        "min_frames": 4,                # 最小帧数
    },
}

# 文件路径配置
PATH_CONFIG = {
    # 默认输入文件路径
    "default_image": "test_image.jpg",
    "default_video": "BV1ex4y1r7a5_crop.mp4",
    
    # 输出目录
    "output_dir": "outputs",
    
    # 日志文件
    "log_file": "inference.log",
}

# 提示词模板
PROMPT_TEMPLATES = {
    # 图像分析提示词
    "image_analysis": [
        "请详细描述这张图片的内容。",
        "这张图片中有什么？",
        "请分析图片中的主要元素。",
        "描述图片的场景和氛围。",
    ],
    
    # 视频分析提示词
    "video_analysis": [
        "请描述这个视频的主要内容。",
        "视频中发生了什么？",
        "请总结视频的关键信息。",
        "分析视频中的主要活动。",
    ],
    
    # 文本对话提示词
    "text_chat": [
        "请回答以下问题：",
        "请解释：",
        "请分析：",
        "请总结：",
    ],
}

# 系统提示词
SYSTEM_PROMPTS = {
    "default": "你是一个有用的AI助手，能够理解和分析图像、视频和文本内容。",
    "detailed": "你是一个专业的AI分析师，擅长详细分析多模态内容，请提供准确、详细的回答。",
    "concise": "你是一个简洁的AI助手，请用简洁明了的语言回答问题。",
}

# 错误处理配置
ERROR_CONFIG = {
    # 是否显示详细错误信息
    "show_detailed_errors": True,
    
    # 是否自动重试
    "auto_retry": True,
    
    # 最大重试次数
    "max_retries": 3,
    
    # 重试间隔（秒）
    "retry_interval": 1,
}

# 性能配置
PERFORMANCE_CONFIG = {
    # 是否启用梯度检查点（节省显存）
    "gradient_checkpointing": True,
    
    # 批处理大小
    "batch_size": 1,
    
    # 是否使用混合精度
    "use_amp": True,
    
    # 内存优化
    "low_cpu_mem_usage": True,
}
