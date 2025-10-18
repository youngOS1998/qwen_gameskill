#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯文本视频分析脚本
通过描述视频内容进行文本分析，避免直接处理视频帧
"""

import os
from openai import OpenAI

def analyze_video_with_text_description(video_description, prompt):
    """
    使用文本描述分析视频
    """
    client = OpenAI(
        api_key=os.getenv('DASHSCOPE_API_KEY'),
        base_url=os.getenv('OPENAI_BASE_HTTP_API_URL'),
    )
    
    # 构建消息，只使用文本
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"视频描述：{video_description}"},
                {"type": "text", "text": f"问题：{prompt}"}
            ]
        }
    ]
    
    completion = client.chat.completions.create(
        model="qwen-vl-max-latest",
        messages=messages,
    )
    
    return completion.choices[0].message.content

def main():
    """主函数"""
    print("纯文本视频分析测试")
    print("=" * 50)
    
    # 视频的文本描述（你可以根据实际情况修改）
    video_descriptions = [
        "这是一个关于日常生活的视频，包含一些普通的场景和活动。",
        "视频展示了一些常见的物体和场景，没有特殊内容。",
        "这是一个普通的视频内容，包含一些基本的视觉元素。",
        "视频中有一些常见的场景和物体，内容比较普通。",
        "这是一个简单的视频，包含一些日常场景。"
    ]
    
    # 简单的分析提示词
    prompts = [
        "请简单描述这个视频的内容。",
        "这个视频展示了什么？",
        "视频中有什么内容？",
        "请总结视频的主要信息。",
        "这个视频的主题是什么？"
    ]
    
    for i, (description, prompt) in enumerate(zip(video_descriptions, prompts), 1):
        print(f"\n测试 {i}:")
        print(f"视频描述: {description}")
        print(f"问题: {prompt}")
        print("-" * 30)
        
        try:
            result = analyze_video_with_text_description(description, prompt)
            print("✓ 分析成功!")
            print(f"结果: {result}")
            
        except Exception as e:
            print(f"✗ 分析失败: {e}")

def check_environment():
    """检查环境变量设置"""
    print("检查环境变量设置...")
    
    api_key = os.getenv('DASHSCOPE_API_KEY')
    base_url = os.getenv('OPENAI_BASE_HTTP_API_URL')
    
    if not api_key:
        print("警告：未设置 DASHSCOPE_API_KEY 环境变量")
    else:
        print("✓ DASHSCOPE_API_KEY 已设置")
    
    if not base_url:
        print("警告：未设置 OPENAI_BASE_HTTP_API_URL 环境变量")
    else:
        print("✓ OPENAI_BASE_HTTP_API_URL 已设置")
    
    if not api_key or not base_url:
        print("\n请设置以下环境变量:")
        print("export DASHSCOPE_API_KEY='your_api_key_here'")
        print("export OPENAI_BASE_HTTP_API_URL='your_base_url_here'")
        return False
    
    return True

if __name__ == "__main__":
    print("Qwen2.5-VL 纯文本视频分析测试")
    print("=" * 50)
    
    # 检查环境变量
    if not check_environment():
        print("\n请先设置必要的环境变量，然后重新运行脚本。")
        exit(1)
    
    print("\n开始纯文本视频分析...")
    main()
    
    print("\n纯文本分析完成！")


