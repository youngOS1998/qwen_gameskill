#!/usr/bin/env python3
"""
视频裁剪脚本 - 将长视频裁剪到15秒以内
"""

import os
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
    
    # 读取视频信息
    vr = VideoReader(input_path, num_threads=1)
    total_frames = len(vr)
    fps = vr.get_avg_fps()
    duration = total_frames / fps
    
    print(f"原始视频信息:")
    print(f"  总帧数: {total_frames}")
    print(f"  帧率: {fps:.2f} FPS")
    print(f"  时长: {duration:.2f} 秒")
    
    # 验证时间范围
    if start_time < 0:
        start_time = 0
    if end_time is None:
        end_time = duration
    if end_time > duration:
        end_time = duration
    if start_time >= end_time:
        print("错误：开始时间必须小于结束时间")
        return
    
    # 计算帧范围
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    target_frames = end_frame - start_frame
    
    print(f"裁剪时间范围: {start_time:.2f}s - {end_time:.2f}s")
    print(f"裁剪帧范围: {start_frame} - {end_frame} ({target_frames} 帧)")
    
    # 读取指定范围的帧
    print("读取视频帧...")
    frame_indices = np.arange(start_frame, end_frame)
    frames = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, C)
    
    # 获取视频尺寸
    height, width = frames.shape[1], frames.shape[2]
    print(f"视频尺寸: {width}x{height}")
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("写入裁剪后的视频...")
    for i, frame in enumerate(frames):
        # 转换颜色空间 BGR -> RGB
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
        
        if (i + 1) % 50 == 0:
            print(f"  已处理: {i + 1}/{target_frames} 帧")
    
    out.release()
    
    # 验证输出视频
    vr_out = VideoReader(output_path, num_threads=1)
    output_duration = len(vr_out) / vr_out.get_avg_fps()
    
    print(f"裁剪完成!")
    print(f"输出视频: {output_path}")
    print(f"输出时长: {output_duration:.2f} 秒")
    print(f"输出帧数: {len(vr_out)}")

if __name__ == "__main__":
    input_video = "BV1uTG3zhEiH_2.mp4"
    output_video = "BV1uTG3zhEiH_2_cropped.mp4"
    
    # 示例：裁剪从第10秒到第25秒的片段
    crop_video(input_video, output_video, start_time=10, end_time=25)
