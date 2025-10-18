#!/usr/bin/env python3
"""
Qwen2.5-VL 调试训练脚本
专门用于调试的简化版本
"""

import os
import sys
import logging
import torch
from pathlib import Path

# 设置项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def setup_debug_environment():
    """设置调试环境"""
    # 设置CUDA环境
    os.environ['CUDA_HOME'] = '/usr/local/cuda-11.8'
    os.environ['PATH'] = f"/usr/local/cuda-11.8/bin:{os.environ.get('PATH', '')}"
    os.environ['LD_LIBRARY_PATH'] = f"/usr/local/cuda-11.8/lib64:/usr/local/cuda-11.8/extras/CUPTI/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    
    # 设置分布式训练环境（单GPU）
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['RANK'] = '0'
    os.environ['LOCAL_RANK'] = '0'
    
    # 设置日志
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('debug_training.log')
        ]
    )
    
    return logging.getLogger(__name__)

def debug_data_loading():
    """调试数据加载过程"""
    logger = logging.getLogger(__name__)
    
    try:
        from qwenvl.data.data_qwen import LazySupervisedDataset
        from qwenvl.train.argument import DataArguments
        from transformers import AutoTokenizer
        
        logger.info("开始调试数据加载...")
        
        # 创建数据参数
        data_args = DataArguments(
            dataset_use="Qwen_my_data",
            data_flatten=True,
            max_pixels=50176,
            min_pixels=784
        )
        
        # 创建tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            model_max_length=8192,
            padding_side="right",
            use_fast=False,
        )
        
        # 创建数据集
        dataset = LazySupervisedDataset(tokenizer=tokenizer, data_args=data_args)
        
        logger.info(f"数据集大小: {len(dataset)}")
        logger.info(f"数据集长度统计: {dataset.lengths[:5]}")  # 显示前5个样本的长度
        
        # 测试加载一个样本
        sample = dataset[0]
        logger.info(f"样本键: {sample.keys()}")
        logger.info(f"input_ids形状: {sample['input_ids'].shape}")
        
        if 'pixel_values' in sample:
            logger.info(f"图像像素值形状: {sample['pixel_values'].shape}")
        if 'pixel_values_videos' in sample:
            logger.info(f"视频像素值形状: {sample['pixel_values_videos'].shape}")
            
        return True
        
    except Exception as e:
        logger.error(f"数据加载调试失败: {e}")
        import traceback
        logger.error(f"详细错误: {traceback.format_exc()}")
        return False

def debug_model_loading():
    """调试模型加载过程"""
    logger = logging.getLogger(__name__)
    
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwenvl.train.argument import ModelArguments
        from qwenvl.train.train_qwen import set_model
        
        logger.info("开始调试模型加载...")
        
        # 创建模型参数
        model_args = ModelArguments(
            model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct",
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
        
        # 加载模型
        logger.info("加载模型...")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
        )
        
        logger.info("设置模型参数...")
        set_model(model_args, model)
        
        # 打印可训练参数
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        logger.info(f"总参数数量: {total_params:,}")
        logger.info(f"可训练参数数量: {trainable_params:,}")
        logger.info(f"可训练参数比例: {100 * trainable_params / total_params:.2f}%")
        
        # 检查LoRA配置
        if hasattr(model, 'peft_config'):
            logger.info("LoRA配置已应用")
            if hasattr(model, 'print_trainable_parameters'):
                model.print_trainable_parameters()
        
        return True
        
    except Exception as e:
        logger.error(f"模型加载调试失败: {e}")
        import traceback
        logger.error(f"详细错误: {traceback.format_exc()}")
        return False

def debug_training_step():
    """调试训练步骤"""
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("开始调试训练步骤...")
        
        # 这里可以添加具体的训练步骤调试
        # 比如前向传播、损失计算等
        
        logger.info("训练步骤调试完成")
        return True
        
    except Exception as e:
        logger.error(f"训练步骤调试失败: {e}")
        import traceback
        logger.error(f"详细错误: {traceback.format_exc()}")
        return False

def main():
    """主函数"""
    logger = setup_debug_environment()
    
    logger.info("=" * 60)
    logger.info("Qwen2.5-VL 调试训练脚本启动")
    logger.info("=" * 60)
    
    # 检查CUDA
    logger.info(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA设备数量: {torch.cuda.device_count()}")
        logger.info(f"当前设备: {torch.cuda.current_device()}")
    
    # 调试数据加载
    logger.info("\n1. 调试数据加载...")
    if not debug_data_loading():
        logger.error("数据加载调试失败，退出")
        return
    
    # 调试模型加载
    logger.info("\n2. 调试模型加载...")
    if not debug_model_loading():
        logger.error("模型加载调试失败，退出")
        return
    
    # 调试训练步骤
    logger.info("\n3. 调试训练步骤...")
    if not debug_training_step():
        logger.error("训练步骤调试失败，退出")
        return
    
    logger.info("\n" + "=" * 60)
    logger.info("所有调试步骤完成！")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
