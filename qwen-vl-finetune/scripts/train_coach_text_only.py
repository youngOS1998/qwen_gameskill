#!/usr/bin/env python3
"""
Qwen2.5-VL Coach数据集微调脚本 - 纯文本版本
专门处理JSON+TXT数据格式，不使用视频处理
"""

# 设置使用的GPU设备 - 在导入torch之前设置
import os
import sys

# 检查是否使用torchrun启动（多GPU训练）
if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
    # torchrun启动，使用torchrun设置的环境变量
    print(f"检测到torchrun启动: RANK={os.environ.get('RANK')}, WORLD_SIZE={os.environ.get('WORLD_SIZE')}")
else:
    # 直接启动，设置单GPU或手动指定GPU
    if len(sys.argv) > 1 and '--gpu-id' in sys.argv:
        gpu_idx = sys.argv[sys.argv.index('--gpu-id') + 1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_idx
        print(f"手动设置GPU设备: {gpu_idx}")
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 默认使用GPU 0
        print("使用默认GPU设备: 0")


import json
import glob
import logging
import torch
import torch.distributed as dist
from pathlib import Path
from typing import Dict, List, Any
from torch.utils.data import Dataset
import transformers



# 设置项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 导入训练相关模块
from qwenvl.train.train_qwen import train
from qwenvl.train.argument import ModelArguments, DataArguments, TrainingArguments


def setup_logging(debug=False):
    """设置日志系统"""
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training_coach_text_only.log')
        ]
    )
    return logging.getLogger(__name__)


def setup_distributed_training():
    """设置分布式训练环境 - 支持单GPU和多GPU训练"""
    if not dist.is_initialized():
        # 检查是否使用torchrun启动
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            # torchrun启动的多GPU训练
            rank = int(os.environ['RANK'])
            world_size = int(os.environ['WORLD_SIZE'])
            local_rank = int(os.environ['LOCAL_RANK'])
            
            print(f"多GPU分布式训练: RANK={rank}, WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")
            
            # 使用torchrun设置的环境变量
            os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', '127.0.0.1')
            os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '29500')
            
        else:
            # 单GPU训练
            print("单GPU训练模式")
            os.environ['MASTER_ADDR'] = '127.0.0.1'
            os.environ['MASTER_PORT'] = str(29500)
            os.environ['WORLD_SIZE'] = '1'
            os.environ['RANK'] = '0'
            os.environ['LOCAL_RANK'] = '0'
        
        # 初始化分布式环境
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')

def validate_jsonl_dataset(jsonl_file: str) -> bool:
    """
    验证JSONL数据集格式是否正确
    
    Args:
        jsonl_file: JSONL文件路径
        
    Returns:
        是否验证通过
    """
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
                    
                    # 检查对话格式
                    for j, conv in enumerate(sample["conversations"]):
                        if "from" not in conv or "value" not in conv:
                            logger.error(f"第 {i+1} 行第 {j+1} 轮对话格式错误")
                            return False
                        if conv["from"] not in ["human", "gpt"]:
                            logger.error(f"第 {i+1} 行第 {j+1} 轮对话角色错误: {conv['from']}")
                            return False
        
        logger.info(f"JSONL数据集验证通过: {jsonl_file}")
        return True
        
    except Exception as e:
        logger.error(f"验证JSONL数据集时出错: {e}")
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Qwen2.5-VL Coach数据集微调脚本 - 纯文本版本')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--jsonl-file', type=str, 
                       default="/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/dataset/012_matched_dataset_short.jsonl", 
                       help='012_matched数据集JSONL文件路径')
    parser.add_argument('--max-samples', type=int, default=None, help='最大样本数')
    parser.add_argument('--output-dir', type=str, default="./output_012_matched_lora", help='输出目录')
    parser.add_argument('--epochs', type=int, default=3, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=1, help='批次大小')
    parser.add_argument('--learning-rate', type=float, default=5e-4, help='学习率')
    parser.add_argument('--gpu-id', type=str, default='1', help='指定使用的GPU设备ID（例如：0,1,2等）')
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
    
    # 设置分布式训练环境 - 必须在创建TrainingArguments之前调用
    setup_distributed_training()
    logger.info("分布式训练环境初始化完成")
    
    # 检查DeepSpeed是否可用
    try:
        import deepspeed
        logger.info(f"DeepSpeed版本: {deepspeed.__version__}")
        logger.info("DeepSpeed可用")
        
        # 检查DeepSpeed配置文件
        ds_config_path = "/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/scripts/ds_config_working.json"
        if os.path.exists(ds_config_path):
            logger.info(f"DeepSpeed配置文件存在: {ds_config_path}")
            with open(ds_config_path, 'r') as f:
                import json
                ds_config = json.load(f)
                if ds_config.get("zero_optimization", {}).get("stage") == 3:
                    logger.info("DeepSpeed ZeRO Stage 3配置正确")
                else:
                    logger.warning("DeepSpeed配置可能不是Stage 3")
        else:
            logger.error(f"DeepSpeed配置文件不存在: {ds_config_path}")
            return
            
    except ImportError:
        logger.error("DeepSpeed不可用！请安装DeepSpeed")
        return
    
    # 获取项目目录
    finetune_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 修改数据集配置，使用我们的JSONL文件
    import sys
    sys.path.insert(0, os.path.join(finetune_dir, "qwenvl", "data"))
    from qwenvl.data import data_dict
    data_dict["Qwen_012_matched"] = {
        "annotation_path": args.jsonl_file,
        "data_path": "",
    }
    logger.info(f"已注册数据集 Qwen_012_matched: {args.jsonl_file}")
    
    # 创建训练参数
    model_args = ModelArguments(
        model_name_or_path="/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        tune_mm_llm=True,
        tune_mm_mlp=True,
        tune_mm_vision=False,  # 012_matched数据集主要是文本数据
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        lora_target_modules="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        lora_bias="none"
    )
    
    # 数据参数 - 完全禁用视频处理，使用纯文本数据集
    data_args = DataArguments(
        dataset_use="Qwen_012_matched",  # 使用我们的数据集
        data_flatten=True,
        video_max_frames=0,  # 不需要视频处理
        video_min_frames=0,
        base_interval=0,
        max_pixels=0,  # 不需要图像处理
        min_pixels=0,
        video_max_frame_pixels=0,
        video_min_frame_pixels=0
    )
    
    # 训练参数 - 支持多GPU分布式训练
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=32,  # 与DeepSpeed配置保持一致
        learning_rate=args.learning_rate,
        weight_decay=0,
        warmup_ratio=0.03,
        max_grad_norm=1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        model_max_length=50000,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        run_name="qwen2vl-coach-multi-gpu-training",
        report_to=[],
        bf16=True,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        eval_strategy="no",
        cache_dir="/home/byang/.cache/huggingface",
        optim="adamw_torch",
        
        # 多GPU分布式训练设置
        local_rank=int(os.environ.get('LOCAL_RANK', -1)),
        ddp_find_unused_parameters=False,
        ddp_backend="nccl" if torch.cuda.is_available() else "gloo",
        
        # 启用DeepSpeed进行内存优化 - 使用经过测试的配置
        deepspeed="./ds_config_working.json",  # 使用经过测试的配置文件
        
        # 设备设置
        use_cpu=False if torch.cuda.is_available() else True,
        no_cuda=not torch.cuda.is_available(),
        
        # 内存优化设置
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        dataloader_drop_last=True,
    )
    
    # 打印配置信息
    logger.info("=" * 50)
    logger.info("Coach数据集训练配置 (纯文本版本)")
    logger.info("=" * 50)
    logger.info(f"输出目录: {args.output_dir}")
    logger.info(f"训练轮数: {args.epochs}")
    logger.info(f"批次大小: {args.batch_size}")
    logger.info(f"学习率: {args.learning_rate}")
    logger.info("=" * 50)
    
    # 设置环境变量，让训练脚本使用我们的JSONL文件
    os.environ['DATASET_FILE'] = args.jsonl_file
    
    # 设置PyTorch内存管理优化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'
    
    try:
        # 切换到正确的目录
        original_cwd = os.getcwd()
        finetune_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.chdir(finetune_dir)
        logger.info(f"切换到工作目录: {finetune_dir}")
        
        # 启动训练
        import sys
        original_argv = sys.argv.copy()
        try:
            sys.argv = [
                'train_coach_text_only.py',
                '--model_name_or_path', model_args.model_name_or_path,
                '--tune_mm_llm', str(model_args.tune_mm_llm),
                '--tune_mm_mlp', str(model_args.tune_mm_mlp),
                '--tune_mm_vision', str(model_args.tune_mm_vision),
                '--use_lora', str(model_args.use_lora),
                '--lora_r', str(model_args.lora_r),
                '--lora_alpha', str(model_args.lora_alpha),
                '--lora_dropout', str(model_args.lora_dropout),
                '--lora_target_modules', model_args.lora_target_modules,
                '--lora_bias', model_args.lora_bias,
                '--dataset_use', data_args.dataset_use,
                '--data_flatten', str(data_args.data_flatten),
                '--video_max_frames', str(data_args.video_max_frames),
                '--video_min_frames', str(data_args.video_min_frames),
                '--base_interval', str(data_args.base_interval),
                '--max_pixels', str(data_args.max_pixels),
                '--min_pixels', str(data_args.min_pixels),
                '--video_max_frame_pixels', str(data_args.video_max_frame_pixels),
                '--video_min_frame_pixels', str(data_args.video_min_frame_pixels),
                '--output_dir', training_args.output_dir,
                '--num_train_epochs', str(training_args.num_train_epochs),
                '--per_device_train_batch_size', str(training_args.per_device_train_batch_size),
                '--per_device_eval_batch_size', str(training_args.per_device_eval_batch_size),
                '--gradient_accumulation_steps', str(training_args.gradient_accumulation_steps),
                '--learning_rate', str(training_args.learning_rate),
                '--weight_decay', str(training_args.weight_decay),
                '--warmup_ratio', str(training_args.warmup_ratio),
                '--max_grad_norm', str(training_args.max_grad_norm),
                '--lr_scheduler_type', training_args.lr_scheduler_type,
                '--logging_steps', str(training_args.logging_steps),
                '--model_max_length', str(training_args.model_max_length),
                '--gradient_checkpointing', str(training_args.gradient_checkpointing),
                '--dataloader_num_workers', str(training_args.dataloader_num_workers),
                '--run_name', training_args.run_name,
                '--report_to', 'none',
                '--bf16', str(training_args.bf16),
                '--save_strategy', training_args.save_strategy,
                '--save_steps', str(training_args.save_steps),
                '--save_total_limit', str(training_args.save_total_limit),
                '--eval_strategy', training_args.eval_strategy,
                '--cache_dir', str(training_args.cache_dir) if training_args.cache_dir else 'None',
                '--local_rank', str(training_args.local_rank),
                '--ddp_find_unused_parameters', str(training_args.ddp_find_unused_parameters),
                '--ddp_backend', training_args.ddp_backend,
            ]
            train(attn_implementation="flash_attention_2")
        finally:
            sys.argv = original_argv
            os.chdir(original_cwd)
        
        # 显示训练后的GPU内存使用情况
        if torch.cuda.is_available():
            logger.info("=" * 50)
            logger.info("GPU内存使用情况 (训练后)")
            logger.info("=" * 50)
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
                memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
                memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                logger.info(f"GPU {i}: {memory_allocated:.2f}GB 已分配, {memory_reserved:.2f}GB 已保留, {memory_total:.2f}GB 总计")
            logger.info("=" * 50)
        
        logger.info("训练完成!")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        if args.debug:
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
