#!/usr/bin/env python3
"""
高级视频裁剪脚本 - 支持指定时间范围进行裁剪
"""

import os
import sys
import argparse
import numpy as np
from decord import VideoReader
import cv2

def crop_video(input_path, output_path, start_time=0, end_time=None):
    """
    裁剪视频到指定时间范围
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径
        start_time: 开始时间（秒）
        end_time: 结束时间（秒），如果为None则裁剪到视频结尾
    """
    print(f"读取视频: {input_path}")
    
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误：输入文件不存在: {input_path}")
        return False
    
    # 读取视频信息
    try:
        vr = VideoReader(input_path, num_threads=1)
        total_frames = len(vr)
        fps = vr.get_avg_fps()
        duration = total_frames / fps
    except Exception as e:
        print(f"错误：无法读取视频文件: {e}")
        return False
    
    print(f"原始视频信息:")
    print(f"  总帧数: {total_frames}")
    print(f"  帧率: {fps:.2f} FPS")
    print(f"  时长: {duration:.2f} 秒")
    
    # 验证时间范围
    if start_time < 0:
        start_time = 0
        print(f"警告：开始时间调整为 0 秒")
    
    if end_time is None:
        end_time = duration
    elif end_time > duration:
        end_time = duration
        print(f"警告：结束时间调整为视频结尾 {duration:.2f} 秒")
    
    if start_time >= end_time:
        print("错误：开始时间必须小于结束时间")
        return False
    
    # 计算帧范围
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    target_frames = end_frame - start_frame
    
    print(f"裁剪时间范围: {start_time:.2f}s - {end_time:.2f}s")
    print(f"裁剪帧范围: {start_frame} - {end_frame} ({target_frames} 帧)")
    
    # 读取指定范围的帧
    print("读取视频帧...")
    try:
        frame_indices = np.arange(start_frame, end_frame)
        frames = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, C)
    except Exception as e:
        print(f"错误：无法读取视频帧: {e}")
        return False
    
    # 获取视频尺寸
    height, width = frames.shape[1], frames.shape[2]
    print(f"视频尺寸: {width}x{height}")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"错误：无法创建输出视频文件: {output_path}")
        return False
    
    print("写入裁剪后的视频...")
    for i, frame in enumerate(frames):
        # 转换颜色空间 RGB -> BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
        
        if (i + 1) % 50 == 0:
            print(f"  已处理: {i + 1}/{target_frames} 帧")
    
    out.release()
    
    # 验证输出视频
    try:
        vr_out = VideoReader(output_path, num_threads=1)
        output_duration = len(vr_out) / vr_out.get_avg_fps()
        
        print(f"裁剪完成!")
        print(f"输出视频: {output_path}")
        print(f"输出时长: {output_duration:.2f} 秒")
        print(f"输出帧数: {len(vr_out)}")
        return True
    except Exception as e:
        print(f"警告：无法验证输出视频: {e}")
        return True  # 仍然返回成功，因为文件可能已经创建

def main():
    parser = argparse.ArgumentParser(description='视频裁剪工具 - 支持指定时间范围')
    parser.add_argument('input', help='输入视频文件路径')
    parser.add_argument('output', help='输出视频文件路径')
    parser.add_argument('--start', type=float, default=0, help='开始时间（秒），默认0')
    parser.add_argument('--end', type=float, default=None, help='结束时间（秒），默认到视频结尾')
    parser.add_argument('--duration', type=float, default=None, help='裁剪时长（秒），与--end互斥')
    
    args = parser.parse_args()
    
    # 处理参数
    start_time = args.start
    end_time = args.end
    
    # 如果指定了duration，计算end_time
    if args.duration is not None:
        if end_time is not None:
            print("错误：--end 和 --duration 不能同时使用")
            sys.exit(1)
        end_time = start_time + args.duration
    
    # 执行裁剪
    success = crop_video(args.input, args.output, start_time, end_time)
    
    if success:
        print("视频裁剪成功完成！")
        sys.exit(0)
    else:
        print("视频裁剪失败！")
        sys.exit(1)

if __name__ == "__main__":
    main()

