#!/usr/bin/env python3
"""
Qwen2.5-VL 游戏解说微调训练脚本 - 修复版本
解决学习率异常和训练卡住的问题
"""

import os
import sys
import logging
import argparse
import torch
import torch.distributed as dist
from pathlib import Path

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
            logging.FileHandler('game_commentary_training_fixed.log')
        ]
    )
    return logging.getLogger(__name__)


def setup_cuda_environment():
    """设置CUDA环境变量"""
    os.environ['CUDA_HOME'] = '/usr/local/cuda-11.8'
    os.environ['PATH'] = f"/usr/local/cuda-11.8/bin:{os.environ.get('PATH', '')}"
    os.environ['LD_LIBRARY_PATH'] = f"/usr/local/cuda-11.8/lib64:/usr/local/cuda-11.8/extras/CUPTI/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"


def create_fixed_training_arguments():
    """创建修复后的训练参数"""
    
    # 模型参数
    model_args = ModelArguments(
        model_name_or_path="/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        tune_mm_llm=True,
        tune_mm_mlp=True,
        tune_mm_vision=False,
        use_lora=True,
        lora_r=16,              # 降低LoRA rank以减少内存使用
        lora_alpha=32,
        lora_dropout=0.1,
        lora_target_modules="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        lora_bias="none"
    )
    
    # 数据参数 - 优化视频处理
    data_args = DataArguments(
        dataset_use="game_commentary",
        data_flatten=True,
        video_max_frames=6,             # 减少视频帧数以降低内存使用
        video_min_frames=4,
        base_interval=4,
        max_pixels=32768,               # 减少像素数以降低内存使用
        min_pixels=784,
        video_max_frame_pixels=16 * 28 * 28,  # 减少视频帧像素
        video_min_frame_pixels=4 * 28 * 28
    )
    
    # 训练参数 - 修复学习率和优化配置
    training_args = TrainingArguments(
        output_dir="./output_game_commentary_fixed",
        num_train_epochs=3,                    # 减少训练轮数
        per_device_train_batch_size=1,         # 减小批次大小
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,         # 减少梯度累积步数
        learning_rate=2e-4,                    # 修复学习率
        weight_decay=0.01,
        warmup_ratio=0.1,                      # 增加warmup比例
        max_grad_norm=1.0,
        lr_scheduler_type="linear",            # 使用线性调度器而不是cosine
        logging_steps=5,                       # 减少日志频率
        model_max_length=2048,                 # 减少最大长度
        gradient_checkpointing=True,
        dataloader_num_workers=0,              # 设置为0避免多进程问题
        run_name="qwen2vl-game-commentary-fixed",
        report_to=[],
        bf16=True,
        save_strategy="steps",
        save_steps=100,                        # 更频繁保存
        save_total_limit=2,
        eval_strategy="no",
        # 不使用DeepSpeed，避免配置问题
        # deepspeed=None,
        cache_dir="/home/byang/.cache/huggingface",
        optim="adamw_torch",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_drop_last=True,             # 丢弃最后一个不完整的批次
        max_steps=500,                         # 限制最大步数，避免无限训练
    )
    
    return model_args, data_args, training_args


def setup_distributed_training():
    """设置分布式训练环境"""
    if not dist.is_initialized():
        # 单GPU训练
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = str(29500)
        os.environ['WORLD_SIZE'] = '1'
        os.environ['RANK'] = '0'
        os.environ['LOCAL_RANK'] = '0'
        
        # 初始化分布式环境
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')


def print_training_info(model_args, data_args, training_args):
    """打印训练配置信息"""
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Qwen2.5-VL 游戏解说微调训练配置 (修复版本)")
    logger.info("=" * 60)
    
    logger.info(f"模型路径: {model_args.model_name_or_path}")
    logger.info(f"LoRA配置: r={model_args.lora_r}, alpha={model_args.lora_alpha}")
    logger.info(f"目标模块: {model_args.lora_target_modules}")
    logger.info(f"训练组件: vision={model_args.tune_mm_vision}, mlp={model_args.tune_mm_mlp}, llm={model_args.tune_mm_llm}")
    
    logger.info(f"数据集: {data_args.dataset_use}")
    logger.info(f"数据扁平化: {data_args.data_flatten}")
    logger.info(f"视频帧数: {data_args.video_min_frames}-{data_args.video_max_frames}")
    logger.info(f"像素范围: {data_args.min_pixels}-{data_args.max_pixels}")
    
    logger.info(f"输出目录: {training_args.output_dir}")
    logger.info(f"训练轮数: {training_args.num_train_epochs}")
    logger.info(f"最大步数: {training_args.max_steps}")
    logger.info(f"批次大小: {training_args.per_device_train_batch_size}")
    logger.info(f"梯度累积: {training_args.gradient_accumulation_steps}")
    logger.info(f"学习率: {training_args.learning_rate}")
    logger.info(f"学习率调度器: {training_args.lr_scheduler_type}")
    logger.info(f"权重衰减: {training_args.weight_decay}")
    logger.info(f"Warmup比例: {training_args.warmup_ratio}")
    logger.info(f"数据加载器工作进程: {training_args.dataloader_num_workers}")
    
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Qwen2.5-VL 游戏解说微调训练 (修复版本)')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--dry-run', action='store_true', help='仅打印配置，不实际训练')
    parser.add_argument('--model-path', type=str, 
                       default="/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5", 
                       help='模型路径')
    parser.add_argument('--output-dir', type=str, default="./output_game_commentary_fixed", help='输出目录')
    parser.add_argument('--epochs', type=int, default=3, help='训练轮数')
    parser.add_argument('--max-steps', type=int, default=500, help='最大训练步数')
    parser.add_argument('--batch-size', type=int, default=1, help='批次大小')
    parser.add_argument('--learning-rate', type=float, default=2e-4, help='学习率')
    parser.add_argument('--lora-r', type=int, default=16, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=32, help='LoRA alpha')
    parser.add_argument('--no-deepspeed', action='store_true', help='不使用DeepSpeed')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging(debug=args.debug)
    
    # 设置CUDA环境
    setup_cuda_environment()
    
    # 创建训练参数
    model_args, data_args, training_args = create_fixed_training_arguments()
    
    # 应用命令行参数覆盖
    model_args.model_name_or_path = args.model_path
    model_args.lora_r = args.lora_r
    model_args.lora_alpha = args.lora_alpha
    training_args.output_dir = args.output_dir
    training_args.num_train_epochs = args.epochs
    training_args.max_steps = args.max_steps
    training_args.per_device_train_batch_size = args.batch_size
    training_args.learning_rate = args.learning_rate
    
    # 如果指定不使用DeepSpeed
    if args.no_deepspeed:
        training_args.deepspeed = None
    
    # 打印训练信息
    print_training_info(model_args, data_args, training_args)
    
    if args.dry_run:
        logger.info("Dry run模式，不执行实际训练")
        return
    
    try:
        # 设置分布式训练
        setup_distributed_training()
        
        logger.info("开始游戏解说微调训练 (修复版本)...")
        
        # 切换到正确的目录
        original_cwd = os.getcwd()
        finetune_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) / "qwen-vl-finetune"
        os.chdir(finetune_dir)
        logger.info(f"切换到工作目录: {finetune_dir}")
        
        # 启动训练
        import sys
        original_argv = sys.argv.copy()
        try:
            sys.argv = [
                'train_game_commentary_fixed.py',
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
                '--max_steps', str(training_args.max_steps),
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
                '--remove_unused_columns', str(training_args.remove_unused_columns),
                '--dataloader_pin_memory', str(training_args.dataloader_pin_memory),
                '--dataloader_drop_last', str(training_args.dataloader_drop_last),
            ]
            
            # 只有在没有禁用DeepSpeed时才添加DeepSpeed参数
            if not args.no_deepspeed and training_args.deepspeed:
                sys.argv.extend(['--deepspeed', training_args.deepspeed])
            
            train(attn_implementation="flash_attention_2")
        finally:
            sys.argv = original_argv
            os.chdir(original_cwd)
        
        logger.info("游戏解说微调训练完成!")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        if args.debug:
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
