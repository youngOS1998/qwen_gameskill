#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 简单推理示例
这是一个简化的推理脚本，适合快速测试和使用
"""

import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def load_model(model_path="Qwen/Qwen2.5-VL-7B-Instruct"):
    """加载模型和处理器"""
    print(f"正在加载模型: {model_path}")
    
    # 检查CUDA是否可用
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载模型 - 使用单GPU避免设备映射问题
    device_map = "cuda:0" if device == "cuda" else device
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="flash_attention_2" if device == "cuda" else None,
        device_map=device_map,
        trust_remote_code=True
    )
    
    # 加载处理器
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    print("模型加载完成!")
    return model, processor


def text_inference(model, processor, text, max_tokens=512):
    """纯文本推理"""
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": text}]
        }
    ]
    
    return generate_response(model, processor, messages, max_tokens)


def image_inference(model, processor, image_path, prompt, max_tokens=512):
    """图像推理"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    return generate_response(model, processor, messages, max_tokens)


def video_inference(model, processor, video_path, prompt, max_tokens=512):
    """视频推理"""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "min_pixels": 4 * 28 * 28,
                    "max_pixels": 256 * 28 * 28,
                },
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    return generate_response(model, processor, messages, max_tokens)


def generate_response(model, processor, messages, max_tokens):
    """生成响应的核心函数"""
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
    
    # 简化设备分配：直接移动到模型的主要设备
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
    """主函数 - 示例用法"""
    # 加载模型
    model, processor = load_model()
    
    print("\n" + "="*50)
    print("Qwen2.5-VL 推理示例")
    print("="*50)
    
    # 示例1: 纯文本推理
    print("\n1. 纯文本推理示例:")
    text_question = "请解释什么是人工智能？"
    print(f"问题: {text_question}")
    try:
        result = text_inference(model, processor, text_question)
        print(f"回答: {result}")
    except Exception as e:
        print(f"错误: {e}")
    
    # 示例2: 图像推理（如果有图像文件）
    print("\n2. 图像推理示例:")
    image_path = "test_image.jpg"  # 替换为你的图像文件路径
    if os.path.exists(image_path):
        image_prompt = "请描述这张图片的内容。"
        print(f"图像: {image_path}")
        print(f"问题: {image_prompt}")
        try:
            result = image_inference(model, processor, image_path, image_prompt)
            print(f"回答: {result}")
        except Exception as e:
            print(f"错误: {e}")
    else:
        print(f"图像文件不存在: {image_path}")
        print("请将图像文件放在当前目录下，或修改 image_path 变量")
    
    # 示例3: 视频推理（如果有视频文件）
    print("\n3. 视频推理示例:")
    video_path = "BV1ex4y1r7a5_crop.mp4"  # 使用你现有的视频文件
    if os.path.exists(video_path):
        video_prompt = "请描述这个视频的主要内容。"
        print(f"视频: {video_path}")
        print(f"问题: {video_prompt}")
        try:
            result = video_inference(model, processor, video_path, video_prompt)
            print(f"回答: {result}")
        except Exception as e:
            print(f"错误: {e}")
    else:
        print(f"视频文件不存在: {video_path}")
        print("请将视频文件放在当前目录下，或修改 video_path 变量")
    
    # 示例4: 交互模式
    print("\n4. 交互模式 (输入 'quit' 退出):")
    while True:
        try:
            user_input = input("\n请输入问题: ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            print("生成中...")
            result = text_inference(model, processor, user_input)
            print(f"回答: {result}")
            
        except KeyboardInterrupt:
            print("\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    main()
