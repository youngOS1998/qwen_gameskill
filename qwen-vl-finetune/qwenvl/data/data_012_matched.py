"""
012_matched数据集的数据加载器
专门处理JSON输入和TXT标签的数据格式
"""

import os
import json
import glob
import logging
from typing import Dict, List, Any
from torch.utils.data import Dataset
import torch
import transformers

logger = logging.getLogger(__name__)


class Lazy012MatchedDataset(Dataset):
    """012_matched数据集的懒加载数据集类"""
    
    def __init__(self, data_root: str, tokenizer: transformers.PreTrainedTokenizer, max_samples: int = None):
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.max_samples = max_samples
        
        # 扫描数据对
        self.data_pairs = self._scan_dataset()
        
        if max_samples and len(self.data_pairs) > max_samples:
            self.data_pairs = self.data_pairs[:max_samples]
            logger.info(f"限制使用前 {max_samples} 个样本")
        
        logger.info(f"012_matched数据集加载完成，共 {len(self.data_pairs)} 个样本")
    
    def _scan_dataset(self) -> List[Dict[str, str]]:
        """扫描数据集目录，返回JSON和TXT文件对的列表"""
        data_pairs = []
        
        # 遍历所有子目录
        for match_dir in glob.glob(os.path.join(self.data_root, "*")):
            if not os.path.isdir(match_dir):
                continue
                
            demos_dir = os.path.join(match_dir, "demos")
            labels_dir = os.path.join(match_dir, "labels")
            
            if not (os.path.exists(demos_dir) and os.path.exists(labels_dir)):
                logger.warning(f"跳过目录 {match_dir}，缺少demos或labels子目录")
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
                else:
                    logger.warning(f"未找到对应的标签文件: {txt_file}")
        
        return data_pairs
    
    def __len__(self):
        return len(self.data_pairs)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        """获取单个训练样本"""
        pair = self.data_pairs[idx]
        
        try:
            # 读取JSON文件
            with open(pair["json_path"], 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            # 读取TXT标签文件
            with open(pair["txt_path"], 'r', encoding='utf-8') as f:
                txt_content = f.read().strip()
            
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
            
            # 使用tokenizer处理对话
            return self._process_conversation(conversation)
            
        except Exception as e:
            logger.error(f"处理文件对时出错 {pair['json_path']}: {e}")
            # 返回一个空的样本
            return self._process_conversation([])
    
    def _process_conversation(self, conversation: List[Dict[str, str]]) -> Dict[str, Any]:
        """处理对话数据，转换为模型输入格式"""
        if not conversation:
            # 返回空样本
            return {
                "input_ids": self.tokenizer.encode("", return_tensors="pt").squeeze(0),
                "labels": self.tokenizer.encode("", return_tensors="pt").squeeze(0),
                "attention_mask": self.tokenizer.encode("", return_tensors="pt").squeeze(0),
            }
        
        # 构造完整的对话文本
        full_text = ""
        for turn in conversation:
            role = turn["from"]
            content = turn["value"]
            
            if role == "human":
                full_text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "gpt":
                full_text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        
        # 添加生成提示
        full_text += "<|im_start|>assistant\n"
        
        # 分词
        input_ids = self.tokenizer.encode(full_text, return_tensors="pt").squeeze(0)
        
        # 创建标签（只对assistant的回复计算损失）
        labels = input_ids.clone()
        
        # 找到assistant回复的开始位置
        assistant_start = None
        for i, token_id in enumerate(input_ids):
            if self.tokenizer.decode([token_id]) == "<|im_start|>":
                if i + 1 < len(input_ids) and self.tokenizer.decode([input_ids[i+1]]) == "assistant":
                    assistant_start = i + 2  # 跳过<|im_start|>assistant
                    break
        
        if assistant_start is not None:
            # 将assistant回复之前的所有token设为IGNORE_INDEX
            labels[:assistant_start] = -100
        else:
            # 如果找不到assistant标记，只对最后一部分计算损失
            labels[:-50] = -100  # 只对最后50个token计算损失
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": torch.ones_like(input_ids),
        }


def make_012_matched_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    """创建012_matched数据模块"""
    
    # 创建数据集
    train_dataset = Lazy012MatchedDataset(
        data_root=data_args.data_root,
        tokenizer=tokenizer,
        max_samples=data_args.max_samples
    )
    
    # 创建数据整理器
    data_collator = DataCollatorFor012Matched(tokenizer=tokenizer)
    
    return {
        "train_dataset": train_dataset,
        "data_collator": data_collator,
    }


class DataCollatorFor012Matched:
    """012_matched数据集的数据整理器"""
    
    def __init__(self, tokenizer: transformers.PreTrainedTokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        """整理批次数据"""
        # 提取所有字段
        input_ids = [instance["input_ids"] for instance in instances]
        labels = [instance["labels"] for instance in instances]
        attention_masks = [instance["attention_mask"] for instance in instances]
        
        # 填充到相同长度
        max_length = max(len(ids) for ids in input_ids)
        
        padded_input_ids = []
        padded_labels = []
        padded_attention_masks = []
        
        for i in range(len(instances)):
            # 填充input_ids
            pad_length = max_length - len(input_ids[i])
            if pad_length > 0:
                padded_input_ids.append(torch.cat([
                    input_ids[i],
                    torch.full((pad_length,), self.tokenizer.pad_token_id, dtype=input_ids[i].dtype)
                ]))
            else:
                padded_input_ids.append(input_ids[i])
            
            # 填充labels
            if pad_length > 0:
                padded_labels.append(torch.cat([
                    labels[i],
                    torch.full((pad_length,), -100, dtype=labels[i].dtype)
                ]))
            else:
                padded_labels.append(labels[i])
            
            # 填充attention_mask
            if pad_length > 0:
                padded_attention_masks.append(torch.cat([
                    attention_masks[i],
                    torch.zeros(pad_length, dtype=attention_masks[i].dtype)
                ]))
            else:
                padded_attention_masks.append(attention_masks[i])
        
        # 堆叠成批次
        batch = {
            "input_ids": torch.stack(padded_input_ids),
            "labels": torch.stack(padded_labels),
            "attention_mask": torch.stack(padded_attention_masks),
        }
        
        return batch
