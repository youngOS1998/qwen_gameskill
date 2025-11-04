#!/usr/bin/env python3
"""
测试012_matched数据集的脚本
验证数据格式和配对关系
"""

import os
import json
import glob
import logging
from pathlib import Path

def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def test_dataset_structure(data_root: str):
    """测试数据集结构"""
    logger = setup_logging()
    
    logger.info(f"测试数据集目录: {data_root}")
    
    if not os.path.exists(data_root):
        logger.error(f"数据集目录不存在: {data_root}")
        return False
    
    # 统计信息
    total_matches = 0
    total_json_files = 0
    total_txt_files = 0
    matched_pairs = 0
    missing_pairs = 0
    
    # 遍历所有匹配目录
    for match_dir in glob.glob(os.path.join(data_root, "*")):
        if not os.path.isdir(match_dir):
            continue
            
        total_matches += 1
        match_name = os.path.basename(match_dir)
        logger.info(f"检查匹配: {match_name}")
        
        demos_dir = os.path.join(match_dir, "demos")
        labels_dir = os.path.join(match_dir, "labels")
        
        if not os.path.exists(demos_dir):
            logger.warning(f"  缺少demos目录: {demos_dir}")
            continue
            
        if not os.path.exists(labels_dir):
            logger.warning(f"  缺少labels目录: {labels_dir}")
            continue
        
        # 统计JSON文件
        json_files = glob.glob(os.path.join(demos_dir, "*.json"))
        total_json_files += len(json_files)
        logger.info(f"  找到 {len(json_files)} 个JSON文件")
        
        # 统计TXT文件
        txt_files = glob.glob(os.path.join(labels_dir, "*.txt"))
        total_txt_files += len(txt_files)
        logger.info(f"  找到 {len(txt_files)} 个TXT文件")
        
        # 检查配对关系
        for json_file in json_files:
            json_basename = os.path.basename(json_file)
            txt_basename = json_basename.replace(".json", ".txt")
            txt_file = os.path.join(labels_dir, txt_basename)
            
            if os.path.exists(txt_file):
                matched_pairs += 1
                logger.debug(f"    ✓ 配对成功: {json_basename} <-> {txt_basename}")
            else:
                missing_pairs += 1
                logger.warning(f"    ✗ 缺少配对: {json_basename} -> {txt_basename}")
    
    # 输出统计结果
    logger.info("=" * 50)
    logger.info("数据集统计结果")
    logger.info("=" * 50)
    logger.info(f"总匹配数: {total_matches}")
    logger.info(f"总JSON文件: {total_json_files}")
    logger.info(f"总TXT文件: {total_txt_files}")
    logger.info(f"成功配对: {matched_pairs}")
    logger.info(f"缺失配对: {missing_pairs}")
    logger.info(f"配对率: {matched_pairs/total_json_files*100:.1f}%" if total_json_files > 0 else "配对率: 0%")
    
    return matched_pairs > 0

def test_sample_data(data_root: str, num_samples: int = 3):
    """测试样本数据"""
    logger = setup_logging()
    
    logger.info(f"测试 {num_samples} 个样本数据")
    
    sample_count = 0
    for match_dir in glob.glob(os.path.join(data_root, "*")):
        if not os.path.isdir(match_dir):
            continue
            
        demos_dir = os.path.join(match_dir, "demos")
        labels_dir = os.path.join(match_dir, "labels")
        
        if not (os.path.exists(demos_dir) and os.path.exists(labels_dir)):
            continue
        
        for json_file in glob.glob(os.path.join(demos_dir, "*.json")):
            if sample_count >= num_samples:
                break
                
            json_basename = os.path.basename(json_file)
            txt_basename = json_basename.replace(".json", ".txt")
            txt_file = os.path.join(labels_dir, txt_basename)
            
            if not os.path.exists(txt_file):
                continue
            
            logger.info(f"样本 {sample_count + 1}:")
            logger.info(f"  JSON文件: {json_file}")
            logger.info(f"  TXT文件: {txt_file}")
            
            try:
                # 读取JSON文件
                with open(json_file, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                
                logger.info(f"  JSON数据大小: {len(json.dumps(json_data))} 字符")
                logger.info(f"  JSON主要字段: {list(json_data.keys())}")
                
                # 读取TXT文件
                with open(txt_file, 'r', encoding='utf-8') as f:
                    txt_content = f.read()
                
                logger.info(f"  TXT内容长度: {len(txt_content)} 字符")
                logger.info(f"  TXT前100字符: {txt_content[:100]}...")
                
                sample_count += 1
                
            except Exception as e:
                logger.error(f"  读取文件时出错: {e}")
                continue
    
    logger.info(f"成功测试 {sample_count} 个样本")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='测试012_matched数据集')
    parser.add_argument('--data-root', type=str, 
                       default="/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/dataset/012_matched",
                       help='数据集根目录')
    parser.add_argument('--samples', type=int, default=3, help='测试样本数量')
    
    args = parser.parse_args()
    
    logger = setup_logging()
    logger.info("开始测试012_matched数据集")
    
    # 测试数据集结构
    if not test_dataset_structure(args.data_root):
        logger.error("数据集结构测试失败")
        return
    
    # 测试样本数据
    test_sample_data(args.data_root, args.samples)
    
    logger.info("数据集测试完成")

if __name__ == "__main__":
    main()
