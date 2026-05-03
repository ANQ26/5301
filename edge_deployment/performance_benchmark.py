import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import time
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class BenchmarkConfig:
    warmup_iterations: int = 10
    test_iterations: int = 100
    batch_sizes: Tuple[int, ...] = (1, 2, 4, 8)
    input_size: Tuple[int, int, int] = (1, 128, 128)
    trajectory_length: int = 100
    trajectory_features: int = 7
    enable_memory_profiling: bool = True
    enable_energy_estimation: bool = True
    cpu_tdp_watts: float = 15.0
    verbose: bool = False


class PerformanceBenchmark:
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or BenchmarkConfig()
        self._results: Dict[str, Any] = {}
    
    def benchmark_latency(
        self,
        model: nn.Module,
        input_tensor: Optional[torch.Tensor] = None,
        device: Optional[str] = None,
        warmup_iterations: Optional[int] = None,
        test_iterations: Optional[int] = None
    ) -> Dict[str, float]:
        warmup_iterations = warmup_iterations or self.config.warmup_iterations
        test_iterations = test_iterations or self.config.test_iterations
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        
        if input_tensor is None:
            input_tensor = torch.randn(
                1,
                *self.config.input_size,
                device=device
            )
        else:
            input_tensor = input_tensor.to(device)
        
        for param in model.parameters():
            param.requires_grad = False
        
        logger.info(f"Warming up for {warmup_iterations} iterations...")
        for _ in range(warmup_iterations):
            with torch.no_grad():
                _ = model(input_tensor)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        logger.info(f"Benchmarking for {test_iterations} iterations...")
        times = []
        
        for _ in range(test_iterations):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            
            with torch.no_grad():
                _ = model(input_tensor)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)
        
        times = np.array(times)
        
        stats = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'p50_ms': float(np.percentile(times, 50)),
            'p90_ms': float(np.percentile(times, 90)),
            'p95_ms': float(np.percentile(times, 95)),
            'p99_ms': float(np.percentile(times, 99)),
            'fps': float(1000.0 / np.mean(times))
        }
        
        logger.info(f"Latency benchmark results:")
        logger.info(f"  Mean: {stats['mean_ms']:.2f} ms")
        logger.info(f"  Std: {stats['std_ms']:.2f} ms")
        logger.info(f"  FPS: {stats['fps']:.2f}")
        
        self._results['latency'] = stats
        
        return stats
    
    def benchmark_throughput(
        self,
        model: nn.Module,
        batch_sizes: Optional[Tuple[int, ...]] = None,
        device: Optional[str] = None,
        duration_seconds: float = 5.0
    ) -> Dict[int, Dict[str, float]]:
        batch_sizes = batch_sizes or self.config.batch_sizes
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        
        for param in model.parameters():
            param.requires_grad = False
        
        throughput_results = {}
        
        for batch_size in batch_sizes:
            input_tensor = torch.randn(
                batch_size,
                *self.config.input_size,
                device=device
            )
            
            logger.info(f"Warming up with batch size {batch_size}...")
            for _ in range(self.config.warmup_iterations):
                with torch.no_grad():
                    _ = model(input_tensor)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            logger.info(f"Benchmarking throughput with batch size {batch_size}...")
            iterations = 0
            start_time = time.perf_counter()
            
            while time.perf_counter() - start_time < duration_seconds:
                with torch.no_grad():
                    _ = model(input_tensor)
                iterations += 1
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            elapsed = end_time - start_time
            
            samples_per_second = (iterations * batch_size) / elapsed
            batches_per_second = iterations / elapsed
            
            throughput_results[batch_size] = {
                'batch_size': batch_size,
                'samples_per_second': samples_per_second,
                'batches_per_second': batches_per_second,
                'total_samples': iterations * batch_size,
                'elapsed_seconds': elapsed
            }
            
            logger.info(f"Batch size {batch_size}: {samples_per_second:.2f} samples/sec")
        
        self._results['throughput'] = throughput_results
        
        return throughput_results
    
    def benchmark_memory(
        self,
        model: nn.Module,
        input_tensor: Optional[torch.Tensor] = None,
        device: Optional[str] = None
    ) -> Dict[str, float]:
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        
        if input_tensor is None:
            input_tensor = torch.randn(
                1,
                *self.config.input_size,
                device=device
            )
        else:
            input_tensor = input_tensor.to(device)
        
        memory_stats = {}
        
        model_size_bytes = sum(
            param.numel() * param.element_size()
            for param in model.parameters()
        )
        model_size_mb = model_size_bytes / (1024 ** 2)
        memory_stats['model_size_mb'] = model_size_mb
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            initial_memory = torch.cuda.memory_allocated()
            
            with torch.no_grad():
                _ = model(input_tensor)
            
            peak_memory = torch.cuda.max_memory_allocated()
            used_memory = peak_memory - initial_memory
            
            memory_stats['cuda_initial_mb'] = initial_memory / (1024 ** 2)
            memory_stats['cuda_peak_mb'] = peak_memory / (1024 ** 2)
            memory_stats['cuda_used_mb'] = used_memory / (1024 ** 2)
            memory_stats['cuda_reserved_mb'] = torch.cuda.memory_reserved() / (1024 ** 2)
        
        import psutil
        process = psutil.Process()
        ram_info = process.memory_info()
        
        memory_stats['ram_rss_mb'] = ram_info.rss / (1024 ** 2)
        memory_stats['ram_vms_mb'] = ram_info.vms / (1024 ** 2)
        
        logger.info(f"Memory benchmark results:")
        logger.info(f"  Model size: {memory_stats['model_size_mb']:.2f} MB")
        logger.info(f"  RAM RSS: {memory_stats['ram_rss_mb']:.2f} MB")
        
        self._results['memory'] = memory_stats
        
        return memory_stats
    
    def benchmark_energy(
        self,
        model: nn.Module,
        input_tensor: Optional[torch.Tensor] = None,
        device: Optional[str] = None,
        iterations: int = 100
    ) -> Dict[str, float]:
        if input_tensor is None:
            input_tensor = torch.randn(1, *self.config.input_size)
        
        latency_stats = self.benchmark_latency(
            model, input_tensor, device,
            warmup_iterations=5,
            test_iterations=iterations
        )
        
        mean_latency_seconds = latency_stats['mean_ms'] / 1000.0
        
        energy_estimates = {}
        
        cpu_energy_joules = self.config.cpu_tdp_watts * mean_latency_seconds
        energy_estimates['cpu_energy_joules_per_inference'] = cpu_energy_joules
        
        energy_estimates['cpu_watts'] = self.config.cpu_tdp_watts
        energy_estimates['latency_seconds'] = mean_latency_seconds
        
        energy_per_1000_inferences = cpu_energy_joules * 1000
        energy_estimates['energy_joules_per_1000_inferences'] = energy_per_1000_inferences
        energy_estimates['energy_wh_per_1000_inferences'] = energy_per_1000_inferences / 3600.0
        
        logger.info(f"Energy estimation:")
        logger.info(f"  Energy per inference: {cpu_energy_joules:.4f} J")
        logger.info(f"  Energy per 1000 inferences: {energy_per_1000_inferences:.2f} J")
        
        self._results['energy'] = energy_estimates
        
        return energy_estimates
    
    def benchmark_multiple_inputs(
        self,
        model: nn.Module,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None,
        device: Optional[str] = None
    ) -> Dict[str, Any]:
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        
        for param in model.parameters():
            param.requires_grad = False
        
        results = {}
        
        if image_input is not None:
            image_input = image_input.to(device)
            
            def image_inference():
                if hasattr(model, 'get_cnn_features'):
                    return model.get_cnn_features(image_input)
                elif hasattr(model, 'cnn'):
                    return model.cnn(image_input)
                else:
                    return model(image_input)
            
            results['image_only'] = self._benchmark_function(
                image_inference, device
            )
            logger.info(f"Image-only inference: {results['image_only']['mean_ms']:.2f} ms")
        
        if trajectory_input is not None:
            trajectory_input = trajectory_input.to(device)
            
            def trajectory_inference():
                if hasattr(model, 'get_lstm_features'):
                    return model.get_lstm_features(trajectory_input)
                elif hasattr(model, 'lstm'):
                    return model.lstm(trajectory_input)
                else:
                    return model(trajectory_input)
            
            results['trajectory_only'] = self._benchmark_function(
                trajectory_inference, device
            )
            logger.info(f"Trajectory-only inference: {results['trajectory_only']['mean_ms']:.2f} ms")
        
        if image_input is not None and trajectory_input is not None:
            def hybrid_inference():
                if hasattr(model, 'forward') and 'image_input' in model.forward.__code__.co_varnames:
                    return model(image_input=image_input, trajectory_input=trajectory_input)
                else:
                    return model(image_input)
            
            results['hybrid'] = self._benchmark_function(
                hybrid_inference, device
            )
            logger.info(f"Hybrid inference: {results['hybrid']['mean_ms']:.2f} ms")
        
        return results
    
    def _benchmark_function(
        self,
        func: Callable,
        device: torch.device
    ) -> Dict[str, float]:
        for _ in range(self.config.warmup_iterations):
            with torch.no_grad():
                _ = func()
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        times = []
        for _ in range(self.config.test_iterations):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            
            with torch.no_grad():
                _ = func()
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)
        
        times = np.array(times)
        
        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'fps': float(1000.0 / np.mean(times))
        }
    
    def compare_models(
        self,
        models: Dict[str, nn.Module],
        input_tensor: Optional[torch.Tensor] = None,
        device: Optional[str] = None
    ) -> Dict[str, Dict[str, float]]:
        comparison = {}
        
        for name, model in models.items():
            logger.info(f"Benchmarking model: {name}")
            
            latency = self.benchmark_latency(model, input_tensor, device)
            memory = self.benchmark_memory(model, input_tensor, device)
            
            comparison[name] = {
                **latency,
                **memory
            }
        
        return comparison
    
    def run_full_benchmark(
        self,
        model: nn.Module,
        image_input: Optional[torch.Tensor] = None,
        trajectory_input: Optional[torch.Tensor] = None,
        device: Optional[str] = None
    ) -> Dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Running full performance benchmark")
        logger.info("=" * 60)
        
        full_results = {}
        
        logger.info("\n1. Latency Benchmark")
        full_results['latency'] = self.benchmark_latency(
            model, image_input, device
        )
        
        logger.info("\n2. Throughput Benchmark")
        full_results['throughput'] = self.benchmark_throughput(
            model, device=device
        )
        
        logger.info("\n3. Memory Benchmark")
        full_results['memory'] = self.benchmark_memory(
            model, image_input, device
        )
        
        logger.info("\n4. Energy Estimation")
        full_results['energy'] = self.benchmark_energy(
            model, image_input, device
        )
        
        if image_input is not None or trajectory_input is not None:
            logger.info("\n5. Multi-input Benchmark")
            full_results['multi_input'] = self.benchmark_multiple_inputs(
                model, image_input, trajectory_input, device
            )
        
        full_results['summary'] = self._generate_summary(full_results)
        
        logger.info("\n" + "=" * 60)
        logger.info("Benchmark Summary")
        logger.info("=" * 60)
        for key, value in full_results['summary'].items():
            logger.info(f"  {key}: {value}")
        
        self._results = full_results
        
        return full_results
    
    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        summary = {}
        
        if 'latency' in results:
            summary['latency_mean_ms'] = results['latency']['mean_ms']
            summary['latency_std_ms'] = results['latency']['std_ms']
            summary['fps'] = results['latency']['fps']
        
        if 'memory' in results:
            summary['model_size_mb'] = results['memory']['model_size_mb']
            summary['ram_rss_mb'] = results['memory']['ram_rss_mb']
        
        if 'energy' in results:
            summary['energy_joules_per_inference'] = results['energy']['cpu_energy_joules_per_inference']
        
        return summary
    
    def get_results(self) -> Dict[str, Any]:
        return self._results.copy()
    
    def save_results(self, filepath: str):
        import json
        
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
                return float(obj)
            elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(x) for x in obj]
            else:
                return obj
        
        serializable_results = convert_to_serializable(self._results)
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Benchmark results saved to: {filepath}")
    
    def print_report(self, results: Optional[Dict[str, Any]] = None):
        if results is None:
            results = self._results
        
        if not results:
            logger.warning("No benchmark results to report")
            return
        
        print("\n" + "=" * 70)
        print("PERFORMANCE BENCHMARK REPORT")
        print("=" * 70)
        
        if 'latency' in results:
            latency = results['latency']
            print("\n[LATENCY]")
            print(f"  Mean:      {latency['mean_ms']:.2f} ms")
            print(f"  Std Dev:   {latency['std_ms']:.2f} ms")
            print(f"  Min:       {latency['min_ms']:.2f} ms")
            print(f"  Max:       {latency['max_ms']:.2f} ms")
            print(f"  Median:    {latency['median_ms']:.2f} ms")
            print(f"  P95:       {latency['p95_ms']:.2f} ms")
            print(f"  P99:       {latency['p99_ms']:.2f} ms")
            print(f"  FPS:       {latency['fps']:.2f}")
        
        if 'throughput' in results:
            print("\n[THROUGHPUT]")
            for batch_size, stats in results['throughput'].items():
                print(f"  Batch {batch_size}:")
                print(f"    Samples/sec: {stats['samples_per_second']:.2f}")
                print(f"    Batches/sec: {stats['batches_per_second']:.2f}")
        
        if 'memory' in results:
            memory = results['memory']
            print("\n[MEMORY]")
            print(f"  Model Size:  {memory['model_size_mb']:.2f} MB")
            print(f"  RAM RSS:     {memory['ram_rss_mb']:.2f} MB")
            if 'cuda_peak_mb' in memory:
                print(f"  CUDA Peak:   {memory['cuda_peak_mb']:.2f} MB")
        
        if 'energy' in results:
            energy = results['energy']
            print("\n[ENERGY ESTIMATION]")
            print(f"  Energy per inference:   {energy['cpu_energy_joules_per_inference']:.4f} J")
            print(f"  Energy per 1000 inf:    {energy['energy_joules_per_1000_inferences']:.2f} J")
            print(f"  Energy per 1000 inf:    {energy['energy_wh_per_1000_inferences']:.4f} Wh")
        
        print("\n" + "=" * 70)
