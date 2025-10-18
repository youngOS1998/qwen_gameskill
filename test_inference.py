#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 推理功能测试脚本
用于验证推理脚本是否正常工作
"""

import os
import sys
import subprocess
import time


def test_dependencies():
    """测试依赖项是否安装"""
    print("检查依赖项...")
    
    dependencies = [
        'transformers',
        'torch',
        'qwen_vl_utils'
    ]
    
    missing = []
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✓ {dep}")
        except ImportError:
            print(f"✗ {dep} 未安装")
            missing.append(dep)
    
    if missing:
        print(f"\n需要安装: pip install {' '.join(missing)}")
        return False
    
    return True


def test_model_loading():
    """测试模型加载"""
    print("\n测试模型加载...")
    
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        import torch
        
        print("正在加载模型（这可能需要几分钟）...")
        start_time = time.time()
        
        # 尝试加载模型
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        
        processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            trust_remote_code=True
        )
        
        load_time = time.time() - start_time
        print(f"✓ 模型加载成功，耗时: {load_time:.2f}秒")
        print(f"✓ 设备: {next(model.parameters()).device}")
        
        return True
        
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return False


def test_text_inference():
    """测试文本推理"""
    print("\n测试文本推理...")
    
    try:
        # 导入推理类
        from qwen_inference import QwenInference
        
        # 初始化推理器
        inference = QwenInference()
        
        # 测试文本推理
        test_text = "你好，请简单介绍一下自己。"
        print(f"测试问题: {test_text}")
        
        result = inference.inference_text(test_text, max_new_tokens=100)
        print(f"✓ 文本推理成功")
        print(f"回答: {result[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ 文本推理失败: {e}")
        return False


def test_file_existence():
    """测试文件是否存在"""
    print("\n检查推理脚本文件...")
    
    files = [
        'qwen_inference.py',
        'simple_inference.py',
        'inference_config.py'
    ]
    
    all_exist = True
    for file in files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} 不存在")
            all_exist = False
    
    return all_exist


def test_simple_inference():
    """测试简化推理脚本"""
    print("\n测试简化推理脚本...")
    
    try:
        # 检查文件是否存在
        if not os.path.exists('simple_inference.py'):
            print("✗ simple_inference.py 不存在")
            return False
        
        print("✓ simple_inference.py 存在")
        print("提示: 可以运行 'python simple_inference.py' 来测试完整功能")
        
        return True
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("Qwen2.5-VL 推理功能测试")
    print("=" * 50)
    
    tests = [
        ("依赖项检查", test_dependencies),
        ("文件存在检查", test_file_existence),
        ("简化推理脚本", test_simple_inference),
        ("模型加载测试", test_model_loading),
        ("文本推理测试", test_text_inference),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            if test_func():
                passed += 1
            else:
                print(f"✗ {test_name} 失败")
        except Exception as e:
            print(f"✗ {test_name} 出错: {e}")
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("✓ 所有测试通过！推理功能正常。")
        print("\n使用方法:")
        print("1. 快速开始: python simple_inference.py")
        print("2. 命令行使用: python qwen_inference.py --mode text --text '你的问题'")
        print("3. 查看帮助: python qwen_inference.py --help")
    else:
        print("✗ 部分测试失败，请检查错误信息并解决问题。")
        print("\n常见解决方案:")
        print("1. 安装缺失的依赖: pip install transformers qwen-vl-utils torch")
        print("2. 检查网络连接（模型下载需要）")
        print("3. 确保有足够的显存或使用CPU模式")


if __name__ == "__main__":
    main()
