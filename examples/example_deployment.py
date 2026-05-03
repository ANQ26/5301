"""
边缘设备部署优化示例脚本
演示如何将模型优化并部署到树莓派等边缘设备
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.logger import get_logger
from models.lightweight_cnn import LightweightCNN, CNNConfig
from models.lstm_model import LSTMModel, LSTMConfig
from models.hybrid_model import HybridModel, HybridConfig
from edge_deployment.raspberry_optimizer import (
    RaspberryOptimizer, RaspberryConfig, RASPBERRY_DEVICE_SPECS
)
from edge_deployment.model_converter import ModelConverter, ConversionConfig
from edge_deployment.performance_benchmark import PerformanceBenchmark, BenchmarkConfig


logger = get_logger(__name__)


def create_test_model(model_type: str = 'hybrid') -> nn.Module:
    if model_type == 'cnn':
        config = CNNConfig(
            input_channels=1,
            input_height=128,
            input_width=128,
            num_classes=10,
            dropout=0.2
        )
        return LightweightCNN(config)
    
    elif model_type == 'lstm':
        config = LSTMConfig(
            input_size=7,
            hidden_size=64,
            num_layers=2,
            num_classes=10,
            dropout=0.2,
            bidirectional=False,
            use_attention=True
        )
        return LSTMModel(config)
    
    elif model_type == 'hybrid':
        config = HybridConfig(
            cnn_input_channels=1,
            cnn_input_size=(128, 128),
            lstm_input_size=7,
            lstm_hidden_size=64,
            lstm_num_layers=2,
            num_classes=10,
            dropout=0.2,
            bidirectional=False,
            use_attention=True,
            fusion_method='concat'
        )
        return HybridModel(config)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def demo_raspberry_device_specs():
    logger.info("=" * 60)
    logger.info("树莓派设备规格示例")
    logger.info("=" * 60)
    
    logger.info("\n支持的树莓派设备规格:")
    for device, specs in RASPBERRY_DEVICE_SPECS.items():
        logger.info(f"\n  {device}:")
        logger.info(f"    CPU 核心数: {specs['cpu_cores']}")
        logger.info(f"    内存大小: {specs['memory_mb']} MB")
        logger.info(f"    CPU 架构: {specs['cpu_arch']}")
        logger.info(f"    支持 NEON: {specs['has_neon']}")
        logger.info(f"    推荐剪枝率: {specs['recommended_pruning']}")
        logger.info(f"    推荐量化: {specs['recommended_quantization']}")


def demo_model_optimization():
    logger.info("\n" + "=" * 60)
    logger.info("模型优化示例 (剪枝 + 量化)")
    logger.info("=" * 60)
    
    model = create_test_model('hybrid')
    
    from models.model_utils import count_parameters, get_model_size_mb
    total_params, trainable_params = count_parameters(model)
    size_mb = get_model_size_mb(model)
    
    logger.info(f"\n原始模型:")
    logger.info(f"  总参数数: {total_params:,}")
    logger.info(f"  可训练参数数: {trainable_params:,}")
    logger.info(f"  模型大小: {size_mb:.2f} MB")
    
    opt_config = RaspberryConfig(
        target_device='raspberry_pi_4',
        enable_quantization=True,
        enable_pruning=True,
        pruning_ratio=0.5,
        cpu_cores=4
    )
    
    optimizer = RaspberryOptimizer(opt_config)
    
    logger.info(f"\n推荐配置 (基于 {opt_config.target_device}):")
    recommended = optimizer.get_recommended_config()
    for key, value in recommended.items():
        if isinstance(value, dict):
            logger.info(f"  {key}:")
            for k, v in value.items():
                logger.info(f"    {k}: {v}")
        else:
            logger.info(f"  {key}: {value}")
    
    logger.info("\n开始模型优化...")
    optimized_model = optimizer.optimize_model(
        model=model,
        quantization=True,
        pruning=True,
        pruning_ratio=0.5
    )
    
    logger.info("\n优化后模型:")
    total_params_opt, trainable_params_opt = count_parameters(optimized_model)
    size_mb_opt = get_model_size_mb(optimized_model)
    logger.info(f"  总参数数: {total_params_opt:,}")
    logger.info(f"  模型大小: {size_mb_opt:.2f} MB")
    logger.info(f"  参数压缩比: {total_params / total_params_opt:.2f}x")
    logger.info(f"  大小压缩比: {size_mb / size_mb_opt:.2f}x")
    
    return model, optimized_model


def demo_model_conversion():
    logger.info("\n" + "=" * 60)
    logger.info("模型格式转换示例")
    logger.info("=" * 60)
    
    model = create_test_model('hybrid')
    
    conv_config = ConversionConfig(
        input_shape=(1, 1, 128, 128),
        opset_version=11,
        optimize=True,
        do_constant_folding=True
    )
    
    converter = ModelConverter(conv_config)
    
    logger.info("\n转换支持状态:")
    info = converter.get_conversion_info(model)
    logger.info(f"  模型参数数: {info['total_parameters']:,}")
    logger.info(f"  模型大小: {info['size_mb']:.2f} MB")
    logger.info(f"  推荐格式: {info['recommended_formats']}")
    
    logger.info("\n可用格式:")
    for fmt, available in info['available_formats'].items():
        status = "✓ 可用" if available else "✗ 不可用"
        logger.info(f"  {fmt}: {status}")
    
    output_dir = './deploy_test'
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"\n1. 转换为 TorchScript...")
    try:
        ts_path = converter.to_torchscript(
            model=model,
            output_path=os.path.join(output_dir, 'model.pt'),
            method='trace'
        )
        logger.info(f"   ✓ TorchScript 模型已保存: {ts_path}")
    except Exception as e:
        logger.error(f"   TorchScript 转换失败: {e}")
    
    logger.info(f"\n2. 转换为 ONNX...")
    try:
        onnx_path = converter.to_onnx(
            model=model,
            output_path=os.path.join(output_dir, 'model.onnx')
        )
        logger.info(f"   ✓ ONNX 模型已保存: {onnx_path}")
    except Exception as e:
        logger.error(f"   ONNX 转换失败: {e}")
    
    logger.info(f"\n3. 移动端优化...")
    try:
        mobile_optimized = converter.optimize_for_mobile(
            model=model,
            quantization=True,
            pruning=True,
            pruning_ratio=0.4
        )
        logger.info(f"   ✓ 移动端优化完成")
        
        from models.model_utils import count_parameters, get_model_size_mb
        total_params, _ = count_parameters(mobile_optimized)
        size_mb = get_model_size_mb(mobile_optimized)
        logger.info(f"   优化后参数数: {total_params:,}")
        logger.info(f"   优化后大小: {size_mb:.2f} MB")
    except Exception as e:
        logger.error(f"   移动端优化失败: {e}")
    
    return converter


def demo_deployment_package():
    logger.info("\n" + "=" * 60)
    logger.info("部署包创建示例")
    logger.info("=" * 60)
    
    model = create_test_model('hybrid')
    output_dir = './deployment_package'
    
    opt_config = RaspberryConfig(
        target_device='raspberry_pi_4',
        enable_quantization=True,
        enable_pruning=True,
        pruning_ratio=0.5
    )
    
    optimizer = RaspberryOptimizer(opt_config)
    
    logger.info(f"\n创建部署包到: {output_dir}")
    package_files = optimizer.create_deployment_package(
        model=model,
        output_dir=output_dir,
        model_name='handwriting_model',
        include_metadata=True
    )
    
    logger.info("\n生成的部署文件:")
    for name, path in package_files.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            logger.info(f"  ✓ {name}: {path} ({size_mb:.2f} MB)")
        else:
            logger.info(f"  ✗ {name}: {path} (未生成)")
    
    logger.info(f"\n生成部署推理脚本...")
    script_path = os.path.join(output_dir, 'inference_script.py')
    optimizer.generate_deployment_script(
        output_path=script_path,
        model_path='./handwriting_model.pt',
        model_type='torchscript'
    )
    
    if os.path.exists(script_path):
        logger.info(f"  ✓ 推理脚本已生成: {script_path}")
    
    return package_files


def demo_performance_benchmark():
    logger.info("\n" + "=" * 60)
    logger.info("性能基准测试示例")
    logger.info("=" * 60)
    
    model = create_test_model('hybrid')
    
    bench_config = BenchmarkConfig(
        warmup_iterations=10,
        test_iterations=100,
        batch_sizes=(1, 2, 4),
        input_size=(1, 128, 128),
        enable_memory_profiling=True,
        enable_energy_estimation=True,
        cpu_tdp_watts=15.0
    )
    
    benchmark = PerformanceBenchmark(bench_config)
    
    dummy_input = torch.randn(1, 1, 128, 128)
    
    logger.info("\n1. 延迟测试...")
    latency_stats = benchmark.benchmark_latency(
        model=model,
        input_tensor=dummy_input,
        warmup_iterations=10,
        test_iterations=50
    )
    
    logger.info(f"   延迟统计 (基于 {bench_config.test_iterations} 次测试):")
    logger.info(f"     平均: {latency_stats['mean_ms']:.2f} ms")
    logger.info(f"     标准差: {latency_stats['std_ms']:.2f} ms")
    logger.info(f"     最小: {latency_stats['min_ms']:.2f} ms")
    logger.info(f"     最大: {latency_stats['max_ms']:.2f} ms")
    logger.info(f"     中位数: {latency_stats['median_ms']:.2f} ms")
    logger.info(f"     P95: {latency_stats['p95_ms']:.2f} ms")
    logger.info(f"     P99: {latency_stats['p99_ms']:.2f} ms")
    logger.info(f"     FPS: {latency_stats['fps']:.2f}")
    
    logger.info("\n2. 吞吐量测试...")
    throughput_stats = benchmark.benchmark_throughput(
        model=model,
        batch_sizes=(1, 2, 4),
        duration_seconds=3.0
    )
    
    logger.info(f"   吞吐量统计:")
    for batch_size, stats in throughput_stats.items():
        logger.info(f"     Batch size {batch_size}:")
        logger.info(f"       样本/秒: {stats['samples_per_second']:.2f}")
        logger.info(f"       批次/秒: {stats['batches_per_second']:.2f}")
    
    logger.info("\n3. 内存测试...")
    memory_stats = benchmark.benchmark_memory(
        model=model,
        input_tensor=dummy_input
    )
    
    logger.info(f"   内存统计:")
    logger.info(f"     模型大小: {memory_stats['model_size_mb']:.2f} MB")
    logger.info(f"     RAM RSS: {memory_stats['ram_rss_mb']:.2f} MB")
    if 'cuda_peak_mb' in memory_stats:
        logger.info(f"     CUDA 峰值: {memory_stats['cuda_peak_mb']:.2f} MB")
    
    logger.info("\n4. 能耗估算...")
    energy_stats = benchmark.benchmark_energy(
        model=model,
        input_tensor=dummy_input,
        iterations=50
    )
    
    logger.info(f"   能耗估算 (基于 CPU TDP = {bench_config.cpu_tdp_watts}W):")
    logger.info(f"     单次推理能耗: {energy_stats['cpu_energy_joules_per_inference']:.4f} J")
    logger.info(f"     1000次推理能耗: {energy_stats['energy_joules_per_1000_inferences']:.2f} J")
    logger.info(f"     1000次推理能耗: {energy_stats['energy_wh_per_1000_inferences']:.4f} Wh")
    
    logger.info("\n5. 完整基准测试...")
    dummy_trajectory = torch.randn(1, 100, 7)
    full_results = benchmark.run_full_benchmark(
        model=model,
        image_input=dummy_input,
        trajectory_input=dummy_trajectory
    )
    
    logger.info("\n基准测试报告:")
    benchmark.print_report(full_results)
    
    results_path = os.path.join('./benchmark_results.json')
    os.makedirs(os.path.dirname(results_path) if os.path.dirname(results_path) else '.', exist_ok=True)
    benchmark.save_results(results_path)
    logger.info(f"\n基准测试结果已保存: {results_path}")
    
    return full_results


def demo_model_comparison():
    logger.info("\n" + "=" * 60)
    logger.info("多模型性能对比示例")
    logger.info("=" * 60)
    
    models = {}
    for model_type in ['cnn', 'lstm', 'hybrid']:
        models[model_type] = create_test_model(model_type)
        from models.model_utils import count_parameters, get_model_size_mb
        params, _ = count_parameters(models[model_type])
        size = get_model_size_mb(models[model_type])
        logger.info(f"  {model_type}: {params:,} 参数, {size:.2f} MB")
    
    benchmark = PerformanceBenchmark()
    
    dummy_input = torch.randn(1, 1, 128, 128)
    
    logger.info("\n运行模型对比测试...")
    comparison = benchmark.compare_models(
        models=models,
        input_tensor=dummy_input
    )
    
    logger.info("\n模型对比结果:")
    for name, stats in comparison.items():
        logger.info(f"\n  {name.upper()}:")
        logger.info(f"    平均延迟: {stats['mean_ms']:.2f} ms")
        logger.info(f"    FPS: {stats['fps']:.2f}")
        logger.info(f"    模型大小: {stats['model_size_mb']:.2f} MB")
    
    return comparison


def main():
    logger.info("\n" + "=" * 60)
    logger.info("边缘设备部署优化模块演示")
    logger.info("=" * 60)
    
    demo_raspberry_device_specs()
    
    demo_model_optimization()
    
    demo_model_conversion()
    
    demo_deployment_package()
    
    demo_performance_benchmark()
    
    demo_model_comparison()
    
    logger.info("\n" + "=" * 60)
    logger.info("演示完成！")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
