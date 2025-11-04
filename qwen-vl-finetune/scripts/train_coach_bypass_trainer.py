#!/usr/bin/env python3
"""
Qwen2.5-VL Coach数据集微调脚本 - 完全绕过Transformers Trainer版本
直接使用DeepSpeed进行训练，确保参数分片正常工作
"""

import os
import sys
import json
import logging
import torch
import deepspeed
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
import argparse
from torch.utils.data import DataLoader
import torch.distributed as dist

# 设置项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from qwenvl.data.data_qwen import make_supervised_data_module


def setup_logging(debug=False):
    """设置日志系统"""
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training_coach_bypass_trainer.log')
        ]
    )
    return logging.getLogger(__name__)


def validate_jsonl_dataset(jsonl_file: str) -> bool:
    """验证JSONL数据集格式是否正确"""
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(jsonl_file):
        logger.error(f"JSONL文件不存在: {jsonl_file}")
        return False
    
    try:
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    sample = json.loads(line)
                    if "conversations" not in sample:
                        logger.error(f"第 {i+1} 行缺少 'conversations' 字段")
                        return False
                    if not isinstance(sample["conversations"], list):
                        logger.error(f"第 {i+1} 行 'conversations' 不是列表")
                        return False
                    if len(sample["conversations"]) < 2:
                        logger.error(f"第 {i+1} 行对话轮数不足")
                        return False
        
        logger.info(f"JSONL数据集验证通过: {jsonl_file}")
        return True
        
    except Exception as e:
        logger.error(f"验证JSONL数据集时出错: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Qwen2.5-VL Coach数据集微调脚本 - 绕过Trainer版本')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--jsonl-file', type=str, 
                       default="/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/dataset/012_matched_dataset.jsonl", 
                       help='012_matched数据集JSONL文件路径')
    parser.add_argument('--max-samples', type=int, default=None, help='最大样本数')
    parser.add_argument('--output-dir', type=str, default="./output_012_matched_lora_bypass", help='输出目录')
    parser.add_argument('--epochs', type=int, default=3, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=1, help='批次大小')
    parser.add_argument('--learning-rate', type=float, default=5e-4, help='学习率')
    parser.add_argument('--local_rank', type=int, default=-1, help='DeepSpeed local rank')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging(debug=args.debug)
    
    # 显示当前使用的GPU设备
    current_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '未设置')
    logger.info(f"当前使用的GPU设备: {current_gpu}")
    if torch.cuda.is_available():
        logger.info(f"可用GPU数量: {torch.cuda.device_count()}")
        logger.info(f"当前GPU设备名称: {torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else '无'}")
        
        # 显示每个GPU的初始内存使用情况
        logger.info("=" * 50)
        logger.info("GPU内存使用情况 (训练前)")
        logger.info("=" * 50)
        for i in range(torch.cuda.device_count()):
            memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            logger.info(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
        logger.info("=" * 50)
    
    # 验证JSONL数据集
    logger.info(f"验证数据集文件: {args.jsonl_file}")
    if not validate_jsonl_dataset(args.jsonl_file):
        logger.error("数据集验证失败，请检查JSONL文件格式")
        return
    
    # 检查DeepSpeed是否可用
    try:
        import deepspeed
        logger.info(f"DeepSpeed版本: {deepspeed.__version__}")
        logger.info("DeepSpeed可用")
    except ImportError:
        logger.error("DeepSpeed不可用！请安装DeepSpeed")
        return
    
    # DeepSpeed配置 - 使用经过测试的配置
    ds_config = {
        "fp16": {"enabled": False},
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": args.batch_size,
        "train_batch_size": args.batch_size * 32 * torch.cuda.device_count(),  # micro_batch * grad_acc * world_size
        "gradient_accumulation_steps": 32,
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
    config_path = "./ds_config_bypass.json"
    with open(config_path, 'w') as f:
        json.dump(ds_config, f, indent=2)
    
    logger.info(f"DeepSpeed配置已保存到: {config_path}")
    
    # 初始化分布式环境
    deepspeed.init_distributed()
    
    # 获取项目目录
    finetune_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 修改数据集配置，使用我们的JSONL文件
    sys.path.insert(0, os.path.join(finetune_dir, "qwenvl", "data"))
    from qwenvl.data import data_dict
    data_dict["Qwen_012_matched"] = {
        "annotation_path": args.jsonl_file,
        "data_path": "",
    }
    logger.info(f"已注册数据集 Qwen_012_matched: {args.jsonl_file}")
    
    # 加载模型（在CPU上）
    logger.info("加载模型到CPU...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        torch_dtype=torch.bfloat16,
        device_map=None  # 不自动移动到GPU
    )
    
    # 配置LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    logger.info(f"LoRA模型配置完成，可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 使用DeepSpeed初始化模型
    logger.info("使用DeepSpeed初始化模型...")
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config=config_path
    )
    
    logger.info("DeepSpeed模型初始化完成")
    
    # 检查GPU内存使用
    logger.info("DeepSpeed初始化后的GPU内存使用情况:")
    for i in range(torch.cuda.device_count()):
        memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
        memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        logger.info(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
    )
    
    # 创建数据集
    logger.info("创建数据集...")
    from qwenvl.train.argument import DataArguments
    data_args = DataArguments(
        dataset_use="Qwen_012_matched",
        data_flatten=True,
        video_max_frames=0,
        video_min_frames=0,
        base_interval=0,
        max_pixels=0,
        min_pixels=0,
        video_max_frame_pixels=0,
        video_min_frame_pixels=0
    )
    
    # 设置图像处理器
    processor = AutoProcessor.from_pretrained(
        "/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
    )
    data_args.image_processor = processor.image_processor
    data_args.model_type = "qwen2.5vl"
    
    # 创建数据模块
    data_module = make_supervised_data_module(tokenizer, data_args)
    train_dataset = data_module["train_dataset"]
    data_collator = data_module["data_collator"]
    
    # 限制样本数量（用于测试）
    if args.max_samples:
        train_dataset.list_data_dict = train_dataset.list_data_dict[:args.max_samples]
        logger.info(f"限制训练样本数量为: {args.max_samples}")
    
    # 创建数据加载器
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=0,
        pin_memory=False
    )
    
    logger.info(f"数据加载器创建完成，批次数量: {len(train_dataloader)}")
    
    # 训练循环
    logger.info("开始训练...")
    model_engine.train()
    
    total_steps = len(train_dataloader) * args.epochs
    current_step = 0
    
    for epoch in range(args.epochs):
        logger.info(f"开始第 {epoch + 1}/{args.epochs} 轮训练")
        
        for step, batch in enumerate(train_dataloader):
            # 将数据移动到GPU
            batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # 前向传播
            outputs = model_engine(**batch)
            loss = outputs.loss
            
            # 反向传播
            model_engine.backward(loss)
            model_engine.step()
            
            current_step += 1
            
            if step % 10 == 0:
                logger.info(f"Epoch {epoch + 1}, Step {step}, Loss: {loss.item():.4f}")
                
                # 检查GPU内存使用
                for i in range(torch.cuda.device_count()):
                    memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
                    memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
                    logger.info(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留")
    
    # 保存模型
    logger.info("保存模型...")
    model_engine.save_checkpoint(args.output_dir)
    
    # 最终内存检查
    logger.info("训练完成后的GPU内存使用情况:")
    for i in range(torch.cuda.device_count()):
        memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
        memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        logger.info(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
    
    logger.info("训练完成!")


if __name__ == "__main__":
    main()
