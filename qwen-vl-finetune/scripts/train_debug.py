#!/usr/bin/env python3
"""
Qwen2.5-VL LoRA训练脚本 - 支持调试模式
替代 sft_7b_lora.sh 的Python实现，便于调试和开发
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

print(sys.path)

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
            logging.FileHandler('training_debug.log')
        ]
    )
    return logging.getLogger(__name__)

def setup_cuda_environment():
    """设置CUDA环境变量"""
    os.environ['CUDA_HOME'] = '/usr/local/cuda-11.8'
    os.environ['PATH'] = f"/usr/local/cuda-11.8/bin:{os.environ.get('PATH', '')}"
    os.environ['LD_LIBRARY_PATH'] = f"/usr/local/cuda-11.8/lib64:/usr/local/cuda-11.8/extras/CUPTI/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"

def setup_huggingface_cache():
    """设置Hugging Face缓存 - 与shell脚本保持一致"""
    # 不设置环境变量，让Hugging Face使用默认缓存机制
    cache_dir = os.path.expanduser("~/.cache/huggingface")
    # 确保缓存目录存在
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir

def check_local_cache(model_name):
    """检查本地缓存是否存在"""
    logger = logging.getLogger(__name__)
    
    # 可能的缓存路径
    cache_paths = [
        f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}",
        f"~/.cache/huggingface/hub/models--{model_name.replace('/', '--').lower()}",
    ]
    
    for cache_path in cache_paths:
        expanded_path = os.path.expanduser(cache_path)
        if os.path.exists(expanded_path):
            # 检查关键文件
            required_files = ['config.json', 'tokenizer.json']
            if all(os.path.exists(os.path.join(expanded_path, f)) for f in required_files):
                logger.info(f"✓ 找到本地缓存: {expanded_path}")
                return expanded_path
    
    logger.warning("✗ 未找到本地缓存，将尝试在线下载")
    return None

def create_training_arguments():
    """创建训练参数"""
    
    # 模型参数
    model_args = ModelArguments(
        model_name_or_path="/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        tune_mm_llm=True,
        tune_mm_mlp=True,
        tune_mm_vision=False,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        lora_target_modules="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        lora_bias="none"
    )
    
    # 数据参数
    data_args = DataArguments(
        dataset_use="Qwen_game_data",
        data_flatten=True,
        video_max_frames=8,
        video_min_frames=4,
        base_interval=4,
        max_pixels=50176,
        min_pixels=784,
        video_max_frame_pixels=32 * 28 * 28,
        video_min_frame_pixels=4 * 28 * 28
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="./output_lora",
        num_train_epochs=10,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=5e-4,
        weight_decay=0,
        warmup_ratio=0.03,
        max_grad_norm=1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        model_max_length=8192,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        run_name="qwen2vl-lora-training",
        report_to=[],
        bf16=True,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=1,
        eval_strategy="no",
        deepspeed="/home/byang/Project/Qwen2.5-VL-main/qwen-vl-finetune/scripts/zero3_lora.json",
        cache_dir="/home/byang/.cache/huggingface",  # 使用默认缓存机制，与shell脚本一致
        optim="adamw_torch"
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

def debug_model_info(model_args, data_args, training_args):
    """打印调试信息"""
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 50)
    logger.info("训练配置调试信息")
    logger.info("=" * 50)
    
    logger.info(f"模型路径: {model_args.model_name_or_path}")
    logger.info(f"LoRA配置: r={model_args.lora_r}, alpha={model_args.lora_alpha}")
    logger.info(f"目标模块: {model_args.lora_target_modules}")
    logger.info(f"训练组件: vision={model_args.tune_mm_vision}, mlp={model_args.tune_mm_mlp}, llm={model_args.tune_mm_llm}")
    
    logger.info(f"数据集: {data_args.dataset_use}")
    logger.info(f"数据扁平化: {data_args.data_flatten}")
    logger.info(f"最大像素: {data_args.max_pixels}, 最小像素: {data_args.min_pixels}")
    
    logger.info(f"输出目录: {training_args.output_dir}")
    logger.info(f"训练轮数: {training_args.num_train_epochs}")
    logger.info(f"批次大小: {training_args.per_device_train_batch_size}")
    logger.info(f"学习率: {training_args.learning_rate}")
    logger.info(f"DeepSpeed配置: {training_args.deepspeed}")
    
    logger.info("=" * 50)

def main():
    parser = argparse.ArgumentParser(description='Qwen2.5-VL LoRA训练脚本')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--dry-run', action='store_true', help='仅打印配置，不实际训练')
    parser.add_argument('--model-path', type=str, default="/home/byang/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5", help='模型路径')
    parser.add_argument('--output-dir', type=str, default="./output_lora", help='输出目录')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=2, help='批次大小')
    parser.add_argument('--learning-rate', type=float, default=5e-4, help='学习率')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging(debug=args.debug)
    
    # 设置CUDA环境
    setup_cuda_environment()
    
    # 设置Hugging Face缓存（与shell脚本保持一致）
    # check_local_cache(args.model_path)
    setup_huggingface_cache()
    logger.info("使用默认缓存机制（与shell脚本一致）")
    
    # 创建训练参数
    model_args, data_args, training_args = create_training_arguments()
    
    # 应用命令行参数覆盖
    model_args.model_name_or_path = args.model_path
    training_args.output_dir = args.output_dir
    training_args.num_train_epochs = args.epochs
    training_args.per_device_train_batch_size = args.batch_size
    training_args.learning_rate = args.learning_rate
    
    # 打印调试信息
    debug_model_info(model_args, data_args, training_args)
    
    if args.dry_run:
        logger.info("Dry run模式，不执行实际训练")
        return
    
    try:
        # 设置分布式训练
        setup_distributed_training()
        
        logger.info("开始训练...")
        
        # 切换到正确的目录（qwen-vl-finetune目录）
        import os
        original_cwd = os.getcwd()
        finetune_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.chdir(finetune_dir)
        logger.info(f"切换到工作目录: {finetune_dir}")
        
        # 启动训练
        # 需要修改 train_qwen.py 来接受参数，或者通过环境变量传递
        import sys
        # 临时修改 sys.argv 来传递参数
        original_argv = sys.argv.copy()
        try:
            sys.argv = [
                'train_debug.py',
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
                '--deepspeed', training_args.deepspeed,
                '--cache_dir', str(training_args.cache_dir) if training_args.cache_dir else 'None',
                # '--optim', str(training_args.optim)
            ]
            train(attn_implementation="flash_attention_2")
        finally:
            sys.argv = original_argv
            # 恢复原来的工作目录
            os.chdir(original_cwd)
        
        logger.info("训练完成!")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        if args.debug:
            import traceback
            logger.error(f"详细错误信息: {traceback.format_exc()}")
        raise

if __name__ == "__main__":
    main()
