#!/usr/bin/env python3
"""
012_matched数据集转换脚本
将JSON+TXT格式的数据转换为适合Qwen2.5-VL训练的JSONL格式
"""

import os
import json
import glob
import logging
from pathlib import Path
from typing import Dict, List, Any

def setup_logging():
    """设置日志系统"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('create_012_matched_dataset.log')
        ]
    )
    return logging.getLogger(__name__)

def scan_data_pairs(data_root: str) -> List[Dict[str, str]]:
    """
    扫描数据集目录，返回JSON和TXT文件对的列表
    
    Args:
        data_root: 数据集根目录
        
    Returns:
        数据对列表，每个元素包含json_path和txt_path
    """
    data_pairs = []
    
    # 遍历所有子目录
    for match_dir in glob.glob(os.path.join(data_root, "*")):
        if not os.path.isdir(match_dir):
            continue
            
        demos_dir = os.path.join(match_dir, "demos")
        labels_dir = os.path.join(match_dir, "labels")
        
        if not (os.path.exists(demos_dir) and os.path.exists(labels_dir)):
            continue
            
        # 扫描demos目录中的JSON文件
        for json_file in glob.glob(os.path.join(demos_dir, "*.json")):
            json_basename = os.path.basename(json_file)
            # 移除.json扩展名，添加.txt扩展名
            txt_basename = json_basename.replace(".json", ".txt")
            txt_file = os.path.join(labels_dir, txt_basename)
            
            if os.path.exists(txt_file):
                data_pairs.append({
                    "json_path": json_file,
                    "txt_path": txt_file,
                    "match_name": os.path.basename(match_dir)
                })
    
    return data_pairs

def create_training_sample(json_data: Dict[str, Any], txt_content: str, match_name: str) -> Dict[str, Any]:
    """
    创建单个训练样本
    
    Args:
        json_data: JSON数据
        txt_content: TXT标签内容
        match_name: 比赛名称
        
    Returns:
        训练样本字典
    """
    # 构造对话格式
    conversation = [
        {
            "from": "human",
            "value": f"请分析这个CS2比赛数据：\n{json.dumps(json_data, ensure_ascii=False, indent=2)}"
        },
        {
            "from": "gpt", 
            "value": txt_content
        }
    ]
    
    return {
        "conversations": conversation,
        "metadata": {
            "match_name": match_name,
            "data_type": "cs2_game_analysis"
        }
    }

def create_dataset_jsonl(data_root: str, output_file: str, max_samples: int = None):
    """
    将012_matched数据集转换为JSONL格式
    
    Args:
        data_root: 数据集根目录
        output_file: 输出JSONL文件路径
        max_samples: 最大样本数
    """
    logger = setup_logging()
    
    # 扫描所有数据对
    logger.info(f"开始扫描数据集目录: {data_root}")
    data_pairs = scan_data_pairs(data_root)
    logger.info(f"找到 {len(data_pairs)} 个数据对")
    
    # 限制样本数量
    if max_samples and len(data_pairs) > max_samples:
        data_pairs = data_pairs[:max_samples]
        logger.info(f"限制使用前 {max_samples} 个样本")
    
    # 创建JSONL文件
    logger.info(f"开始创建数据集文件: {output_file}")
    successful_samples = 0
    failed_samples = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, pair in enumerate(data_pairs):
            try:
                # 读取JSON文件
                with open(pair["json_path"], 'r', encoding='utf-8') as json_f:
                    json_data = json.load(json_f)
                
                # 读取TXT标签文件
                with open(pair["txt_path"], 'r', encoding='utf-8') as txt_f:
                    txt_content = txt_f.read().strip()
                
                # 创建训练样本
                training_sample = create_training_sample(
                    json_data, 
                    txt_content, 
                    pair["match_name"]
                )
                
                # 写入JSONL文件
                f.write(json.dumps(training_sample, ensure_ascii=False) + '\n')
                successful_samples += 1
                
                if (i + 1) % 100 == 0:
                    logger.info(f"已处理 {i + 1} 个样本")
                    
            except Exception as e:
                logger.error(f"处理文件对时出错 {pair['json_path']}: {e}")
                failed_samples += 1
                continue
    
    logger.info(f"数据集创建完成!")
    logger.info(f"成功处理: {successful_samples} 个样本")
    logger.info(f"失败: {failed_samples} 个样本")
    logger.info(f"保存到: {output_file}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='012_matched数据集转换脚本')
    parser.add_argument('--data-root', type=str, 
                       default="/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/dataset/012_matched",
                       help='012_matched数据集根目录')
    parser.add_argument('--output-file', type=str, 
                       default="/home/byang/Project/Qwen2.5-VL-main/012_matched_dataset.jsonl",
                       help='输出JSONL文件路径')
    parser.add_argument('--max-samples', type=int, default=None, 
                       help='最大样本数（用于测试）')
    
    args = parser.parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.data_root):
        print(f"错误: 数据目录不存在: {args.data_root}")
        return
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output_file)
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建数据集
    create_dataset_jsonl(args.data_root, args.output_file, args.max_samples)

if __name__ == "__main__":
    main()
