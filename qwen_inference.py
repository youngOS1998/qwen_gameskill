#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 模型推理脚本
支持图像、视频和文本的多模态推理
"""

import os
import sys
import argparse
import torch
from pathlib import Path
from typing import Optional, List, Union
import warnings
warnings.filterwarnings("ignore")

# 导入必要的库
try:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保已安装必要的依赖:")
    print("pip install transformers qwen-vl-utils torch")
    sys.exit(1)


class QwenInference:
    """Qwen2.5-VL 推理类"""
    
    def __init__(self, 
                 model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 device: str = "auto",
                 torch_dtype: str = "auto",
                 use_flash_attention: bool = True):
        """
        初始化推理模型
        
        Args:
            model_path: 模型路径或名称
            device: 设备类型 ("auto", "cuda", "cpu")
            torch_dtype: 数据类型 ("auto", "bfloat16", "float16", "float32")
            use_flash_attention: 是否使用Flash Attention
        """
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.use_flash_attention = use_flash_attention
        
        print(f"正在加载模型: {model_path}")
        self._load_model()
        print("模型加载完成!")
    
    def _load_model(self):
        """加载模型和处理器"""
        # 设置数据类型
        if self.torch_dtype == "auto":
            if torch.cuda.is_available():
                dtype = torch.bfloat16
            else:
                dtype = torch.float32
        elif self.torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif self.torch_dtype == "float16":
            dtype = torch.float16
        else:
            dtype = torch.float32
        
        # 设置注意力实现
        attn_implementation = "flash_attention_2" if self.use_flash_attention else None
        
        # 加载模型 - 使用更保守的设备分配策略
        if self.device == "auto" and torch.cuda.is_available():
            # 对于auto模式，如果有多GPU，强制使用单GPU避免设备映射问题
            device_map = "cuda:0"
        else:
            device_map = self.device
            
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
            device_map=device_map,
            trust_remote_code=True
        )
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )
        
        print(f"模型设备: {next(self.model.parameters()).device}")
        print(f"数据类型: {dtype}")
        print(f"Flash Attention: {attn_implementation is not None}")
        print(f"设备映射: {device_map}")
    
    def inference_text(self, text: str, max_new_tokens: int = 512) -> str:
        """
        纯文本推理
        
        Args:
            text: 输入文本
            max_new_tokens: 最大生成token数
            
        Returns:
            生成的文本
        """
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": text}]
            }
        ]
        
        return self._generate_response(messages, max_new_tokens)
    
    def inference_image(self, 
                       image_path: str, 
                       text: str, 
                       max_new_tokens: int = 512) -> str:
        """
        图像推理
        
        Args:
            image_path: 图像文件路径
            text: 问题描述
            max_new_tokens: 最大生成token数
            
        Returns:
            生成的文本
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": text}
                ]
            }
        ]
        
        return self._generate_response(messages, max_new_tokens)
    
    def inference_video(self, 
                       video_path: str, 
                       text: str, 
                       max_new_tokens: int = 512,
                       max_pixels: int = 256 * 28 * 28,
                       min_pixels: int = 4 * 28 * 28) -> str:
        """
        视频推理
        
        Args:
            video_path: 视频文件路径
            text: 问题描述
            max_new_tokens: 最大生成token数
            max_pixels: 最大像素数
            min_pixels: 最小像素数
            
        Returns:
            生成的文本
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "min_pixels": min_pixels,
                        "max_pixels": max_pixels,
                    },
                    {"type": "text", "text": text}
                ]
            }
        ]
        
        return self._generate_response(messages, max_new_tokens)
    
    def inference_multimodal(self, 
                           content: List[dict], 
                           max_new_tokens: int = 512) -> str:
        """
        多模态推理（支持图像、视频、文本混合）
        
        Args:
            content: 内容列表，每个元素包含type和对应的数据
            max_new_tokens: 最大生成token数
            
        Returns:
            生成的文本
        """
        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        
        return self._generate_response(messages, max_new_tokens)
    
    def _generate_response(self, messages: List[dict], max_new_tokens: int) -> str:
        """
        生成响应的核心方法
        
        Args:
            messages: 消息列表
            max_new_tokens: 最大生成token数
            
        Returns:
            生成的文本
        """
        try:
            # 应用聊天模板
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            # 处理视觉信息
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )
            
            # 处理输入
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                **video_kwargs,
            )
            
            # 简化设备分配：直接移动到模型的主要设备
            inputs = inputs.to(next(self.model.parameters()).device)
            
            # 生成响应
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            
            # 解码输出
            generated_ids_trimmed = [
                out_ids[len(in_ids):] 
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )
            
            return output_text[0]
            
        except Exception as e:
            raise RuntimeError(f"推理过程中出现错误: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Qwen2.5-VL 模型推理脚本")
    parser.add_argument("--model_path", type=str, 
                       default="Qwen/Qwen2.5-VL-7B-Instruct",
                       help="模型路径或名称")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cuda", "cpu"],
                       help="设备类型")
    parser.add_argument("--dtype", type=str, default="auto",
                       choices=["auto", "bfloat16", "float16", "float32"],
                       help="数据类型")
    parser.add_argument("--no_flash_attn", action="store_true",
                       help="禁用Flash Attention")
    parser.add_argument("--max_tokens", type=int, default=512,
                       help="最大生成token数")
    
    # 推理类型
    parser.add_argument("--mode", type=str, required=True,
                       choices=["text", "image", "video", "interactive"],
                       help="推理模式")
    
    # 输入参数
    parser.add_argument("--text", type=str, help="输入文本")
    parser.add_argument("--image", type=str, help="图像文件路径")
    parser.add_argument("--video", type=str, help="视频文件路径")
    parser.add_argument("--prompt", type=str, help="问题描述")
    
    args = parser.parse_args()
    
    # 初始化推理器
    try:
        inference = QwenInference(
            model_path=args.model_path,
            device=args.device,
            torch_dtype=args.dtype,
            use_flash_attention=not args.no_flash_attn
        )
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 根据模式进行推理
    if args.mode == "text":
        if not args.text:
            print("错误: 文本模式需要提供 --text 参数")
            return
        
        print(f"输入文本: {args.text}")
        print("生成中...")
        result = inference.inference_text(args.text, args.max_tokens)
        print(f"输出: {result}")
    
    elif args.mode == "image":
        if not args.image or not args.prompt:
            print("错误: 图像模式需要提供 --image 和 --prompt 参数")
            return
        
        print(f"图像文件: {args.image}")
        print(f"问题: {args.prompt}")
        print("生成中...")
        result = inference.inference_image(args.image, args.prompt, args.max_tokens)
        print(f"输出: {result}")
    
    elif args.mode == "video":
        if not args.video or not args.prompt:
            print("错误: 视频模式需要提供 --video 和 --prompt 参数")
            return
        
        print(f"视频文件: {args.video}")
        print(f"问题: {args.prompt}")
        print("生成中...")
        result = inference.inference_video(args.video, args.prompt, args.max_tokens)
        print(f"输出: {result}")
    
    elif args.mode == "interactive":
        print("进入交互模式 (输入 'quit' 退出)")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n请输入问题: ").strip()
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not user_input:
                    continue
                
                print("生成中...")
                result = inference.inference_text(user_input, args.max_tokens)
                print(f"回答: {result}")
                
            except KeyboardInterrupt:
                print("\n退出交互模式")
                break
            except Exception as e:
                print(f"错误: {e}")


if __name__ == "__main__":
    main()
