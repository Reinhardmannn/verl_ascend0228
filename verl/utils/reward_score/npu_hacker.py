'''
用于检测和提升npu aicore 利用率
'''
import threading
import numpy as np
import time
import subprocess
import os
import re
import torch
import torch_npu
from typing import List, Dict, Optional
import concurrent.futures

def get_npu_utilization(npu_id: int = 0) -> float:
    try:
        # 方法1：使用npu-smi命令获取单个NPU利用率
        result = subprocess.run(
            ['npu-smi', 'info', '-t', 'usages', '-i', str(npu_id)],
            capture_output=True,
            text=True,
            timeout=20
        )
        
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                # 匹配不同语言的输出
                patterns = [
                    r'Aicore Usage Rate\s*:\s*(\d+\.?\d*)%?',
                    r'利用率\s*:\s*(\d+\.?\d*)%?',
                    r'Usage Rate\s*:\s*(\d+\.?\d*)%?'
                ]
                
                for pattern in patterns:
                    match = re.search(pattern, line)
                    if match:
                        utilization = float(match.group(1))
                        if utilization > 1:  # 百分比转换为小数
                            utilization /= 100.0
                        return min(max(utilization, 0.0), 1.0)  # 确保在0-1范围内
                        
    except Exception as e:
        print(f"获取NPU {npu_id} 利用率失败: {e}")
    
    return 0.0


def create_matrix_workload(size: int = 500, npu_id: int = 0) -> np.ndarray:
    try:
        # 设置设备
        device = torch.device(f'npu:{npu_id}')
        
        # 创建持久化的张量，避免被GC回收
        A = torch.randn(size, size, device=device)
        B = torch.randn(size, size, device=device)
        C = torch.randn(size, size, device=device)
        
        # 执行多个计算操作形成循环，确保持续计算
        start_time = time.time()
        operations = 0
        duration_ms = 100
        while time.time() - start_time < (duration_ms / 1000.0):
            # 多个矩阵操作
            C = torch.matmul(A, B)
            C = torch.matmul(C, A.T)
            C = torch.matmul(C, B.T)
            
            # 激活函数操作
            C = torch.relu(C)
            C = torch.sigmoid(C)
            
            # 归一化操作
            C = torch.nn.functional.layer_norm(C, [size, size])
            
            # 确保计算执行
            torch.npu.synchronize(device)
            
            operations += 1
            
            # 偶尔更新输入以避免优化
            if operations % 10 == 0:
                A = A * 0.99 + torch.randn_like(A) * 0.01
                B = B * 0.99 + torch.randn_like(B) * 0.01
        
        # 返回一个结果避免被优化掉
        result = torch.sum(C)
        result = result.cpu()
        
        # 清理（但保留一些张量在内存中）
        if operations < 5:
            del A, B, C
        
        return operations
        
    except Exception as e:
        print(f"NPU {npu_id} 持续负载生成失败: {e}")
        return 0