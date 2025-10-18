#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用本地Qwen2.5-VL模型进行视频分析
避免API内容审核问题
"""

import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

def load_local_model():
    """加载本地模型"""
    print("正在加载本地Qwen2.5-VL模型...")
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else None,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True
    )
    
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        trust_remote_code=True
    )
    
    print("模型加载完成!")
    return model, processor

def analyze_video_local(model, processor, video_path, prompt, max_tokens=512, 
                       video_fps=1.0, max_frames=8, max_pixels=128*28*28):
    """使用本地模型分析视频"""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    
    # 构建消息
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "min_pixels": 4 * 28 * 28,
                    "max_pixels": max_pixels,  # 可调整的最大像素
                    "fps": video_fps,  # 可调整的帧率
                    "min_frames": 2,  # 最少2帧
                    "max_frames": max_frames,  # 可调整的最大帧数
                },
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # 应用聊天模板
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # 处理视觉信息
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    
    # 处理输入
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    
    # 移动到模型设备
    inputs = inputs.to(next(model.parameters()).device)
    
    # 生成响应
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=max_tokens,
            do_sample=False,
        )
    
    # 解码输出
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )
    
    return output_text[0]

def main():
    """主函数"""
    video_file = "BV1ex4y1r7a5_crop.mp4"
    
    if not os.path.exists(video_file):
        print(f"错误：视频文件 {video_file} 不存在！")
        return
    
    print("本地Qwen2.5-VL视频分析测试")
    print("=" * 50)
    
    # 加载模型
    model, processor = load_local_model()
    
    # 测试提示词
    prompts = [
        "请简单描述这个视频的主要内容。",
        "这个视频展示了什么场景？",
        "请总结视频中的主要活动。",
        "视频中有什么物体或人物？",
        "请描述视频的整体氛围。"
    ]
    
    # 定义不同的显存优化级别
    memory_configs = [
        {"name": "低显存模式", "fps": 0.5, "max_frames": 4, "max_pixels": 64*28*28},
        {"name": "中显存模式", "fps": 1.0, "max_frames": 8, "max_pixels": 128*28*28},
        {"name": "高显存模式", "fps": 2.0, "max_frames": 16, "max_pixels": 256*28*28},
    ]
    
    for config in memory_configs:
        print(f"\n{'='*50}")
        print(f"测试配置: {config['name']}")
        print(f"帧率: {config['fps']}fps, 最大帧数: {config['max_frames']}, 最大像素: {config['max_pixels']}")
        print(f"{'='*50}")
        
        for i, prompt in enumerate(prompts[:2], 1):  # 只测试前两个提示词
            print(f"\n测试 {i}: {prompt}")
            print("-" * 30)
            
            try:
                print("分析中...")
                result = analyze_video_local(
                    model, processor, video_file, prompt,
                    video_fps=config['fps'],
                    max_frames=config['max_frames'],
                    max_pixels=config['max_pixels']
                )
                print("✓ 分析成功!")
                print(f"结果: {result}")
                break  # 如果成功，跳出循环
                
            except torch.cuda.OutOfMemoryError as e:
                print(f"✗ 显存不足: {e}")
                print("尝试下一个配置...")
                continue
                
            except Exception as e:
                print(f"✗ 分析失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 如果成功，就停止测试其他配置
        if 'result' in locals():
            break

def check_dependencies():
    """检查依赖项"""
    print("检查依赖项...")
    
    try:
        import torch
        print("✓ torch")
    except ImportError:
        print("✗ torch 未安装")
        return False
    
    try:
        import transformers
        print("✓ transformers")
    except ImportError:
        print("✗ transformers 未安装")
        return False
    
    try:
        import qwen_vl_utils
        print("✓ qwen_vl_utils")
    except ImportError:
        print("✗ qwen_vl_utils 未安装")
        return False
    
    return True

if __name__ == "__main__":
    print("Qwen2.5-VL 本地视频分析测试")
    print("=" * 50)
    
    # 检查依赖项
    if not check_dependencies():
        print("\n请先安装必要的依赖项:")
        print("pip install torch transformers qwen-vl-utils")
        exit(1)
    
    print("\n开始本地视频分析...")
    main()
    
    print("\n本地分析完成！")
