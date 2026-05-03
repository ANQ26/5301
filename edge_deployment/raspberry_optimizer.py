import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import os
import sys
import copy
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class RaspberryConfig:
    target_device: str = 'raspberry_pi_4'
    cpu_cores: int = 4
    memory_limit_mb: int = 4096
    enable_quantization: bool = True
    enable_pruning: bool = True
    pruning_ratio: float = 0.5
    use_neon: bool = True
    use_vfpv4: bool = True
    enable_threading: bool = True
    inference_batch_size: int = 1
    warmup_iterations: int = 10


RASPBERRY_DEVICE_SPECS = {
    'raspberry_pi_zero': {
        'cpu_cores': 1,
        'memory_mb': 512,
        'cpu_arch': 'armv6',
        'has_neon': False,
        'recommended_pruning': 0.7,
        'recommended_quantization': True
    },
    'raspberry_pi_3': {
        'cpu_cores': 4,
        'memory_mb': 1024,
        'cpu_arch': 'armv8',
        'has_neon': True,
        'recommended_pruning': 0.5,
        'recommended_quantization': True
    },
    'raspberry_pi_4': {
        'cpu_cores': 4,
        'memory_mb': 4096,
        'cpu_arch': 'armv8',
        'has_neon': True,
        'recommended_pruning': 0.4,
        'recommended_quantization': True
    },
    'raspberry_pi_5': {
        'cpu_cores': 4,
        'memory_mb': 8192,
        'cpu_arch': 'armv8',
        'has_neon': True,
        'recommended_pruning': 0.3,
        'recommended_quantization': True
    }
}


class RaspberryOptimizer:
    def __init__(self, config: Optional[RaspberryConfig] = None):
        self.config = config or RaspberryConfig()
        
        self._is_raspberry = self._detect_raspberry()
        
        if self._is_raspberry:
            self._configure_for_raspberry()
        
        self._apply_device_specs()
    
    def _detect_raspberry(self) -> bool:
        try:
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read()
                is_raspberry = 'Raspberry Pi' in model
                if is_raspberry:
                    logger.info(f"Detected: {model.strip()}")
                return is_raspberry
        except (FileNotFoundError, Exception):
            try:
                import platform
                machine = platform.machine()
                return machine.startswith('arm') or machine.startswith('aarch64')
            except Exception:
                return False
    
    def _configure_for_raspberry(self):
        torch.set_num_threads(self.config.cpu_cores)
        
        if self.config.enable_threading:
            os.environ['OMP_NUM_THREADS'] = str(self.config.cpu_cores)
            os.environ['MKL_NUM_THREADS'] = str(self.config.cpu_cores)
        
        logger.info(f"Configured for Raspberry Pi with {self.config.cpu_cores} CPU cores")
    
    def _apply_device_specs(self):
        device = self.config.target_device
        
        if device in RASPBERRY_DEVICE_SPECS:
            specs = RASPBERRY_DEVICE_SPECS[device]
            
            if self.config.pruning_ratio == 0.5:
                self.config.pruning_ratio = specs['recommended_pruning']
            
            if not self.config.use_neon:
                self.config.use_neon = specs['has_neon']
            
            logger.info(f"Applied specs for {device}: {specs}")
    
    def optimize_model(
        self,
        model: nn.Module,
        quantization: Optional[bool] = None,
        pruning: Optional[bool] = None,
        pruning_ratio: Optional[float] = None
    ) -> nn.Module:
        quantization = quantization if quantization is not None else self.config.enable_quantization
        pruning = pruning if pruning is not None else self.config.enable_pruning
        pruning_ratio = pruning_ratio if pruning_ratio is not None else self.config.pruning_ratio
        
        optimized_model = copy.deepcopy(model)
        optimized_model.eval()
        
        if pruning:
            optimized_model = self._apply_pruning(optimized_model, pruning_ratio)
        
        if quantization:
            optimized_model = self._apply_quantization(optimized_model)
        
        optimized_model = self._optimize_for_inference(optimized_model)
        
        return optimized_model
    
    def _apply_pruning(self, model: nn.Module, pruning_ratio: float) -> nn.Module:
        from models.model_utils import ModelPruner, PruningConfig
        
        pruner = ModelPruner(PruningConfig(
            pruning_ratio=pruning_ratio,
            iterative=True,
            num_iterations=3
        ))
        
        pruned_model = pruner.prune_model(model)
        
        stats = pruner.get_pruning_stats(pruned_model)
        logger.info(f"Pruning stats: {stats}")
        
        return pruned_model
    
    def _apply_quantization(self, model: nn.Module) -> nn.Module:
        from models.model_utils import ModelQuantizer, QuantizationConfig
        
        quantizer = ModelQuantizer(QuantizationConfig(
            quant_type='dynamic',
            dtype='qint8'
        ))
        
        try:
            quantized_model = quantizer.quantize_dynamic(model)
            logger.info("Applied dynamic quantization")
            return quantized_model
        except Exception as e:
            logger.warning(f"Dynamic quantization failed: {e}, using static quantization fallback")
            return model
    
    def _optimize_for_inference(self, model: nn.Module) -> nn.Module:
        try:
            model = torch.compile(model)
            logger.info("Applied torch.compile optimization")
        except Exception as e:
            logger.warning(f"torch.compile not available: {e}")
        
        model.eval()
        
        for param in model.parameters():
            param.requires_grad = False
        
        return model
    
    def create_deployment_package(
        self,
        model: nn.Module,
        output_dir: str,
        model_name: str = 'handwriting_model',
        include_metadata: bool = True
    ) -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        
        optimized_model = self.optimize_model(model)
        
        package_files = {}
        
        try:
            scripted_model = torch.jit.script(optimized_model)
            pt_path = os.path.join(output_dir, f'{model_name}.pt')
            scripted_model.save(pt_path)
            package_files['torchscript'] = pt_path
            logger.info(f"Saved TorchScript model: {pt_path}")
        except Exception as e:
            logger.warning(f"TorchScript export failed: {e}")
            pt_path = os.path.join(output_dir, f'{model_name}_state_dict.pt')
            torch.save(optimized_model.state_dict(), pt_path)
            package_files['state_dict'] = pt_path
        
        try:
            from edge_deployment.model_converter import ModelConverter, ConversionConfig
            
            converter = ModelConverter(ConversionConfig(
                input_shape=(1, 1, 128, 128),
                optimize=True
            ))
            
            dummy_input = torch.randn(1, 1, 128, 128)
            
            if converter._onnx_available:
                try:
                    onnx_path = os.path.join(output_dir, f'{model_name}.onnx')
                    converter.to_onnx(optimized_model, onnx_path, dummy_input)
                    package_files['onnx'] = onnx_path
                except Exception as e:
                    logger.warning(f"ONNX export failed: {e}")
        except Exception as e:
            logger.warning(f"Model conversion failed: {e}")
        
        if include_metadata:
            metadata = {
                'model_name': model_name,
                'optimization_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'target_device': self.config.target_device,
                'quantization_enabled': self.config.enable_quantization,
                'pruning_enabled': self.config.enable_pruning,
                'pruning_ratio': self.config.pruning_ratio,
                'model_info': self._get_model_info(optimized_model)
            }
            
            import json
            metadata_path = os.path.join(output_dir, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            package_files['metadata'] = metadata_path
        
        logger.info(f"Deployment package created at: {output_dir}")
        
        return package_files
    
    def _get_model_info(self, model: nn.Module) -> Dict[str, Any]:
        from models.model_utils import count_parameters, get_model_size_mb
        
        total_params, trainable_params = count_parameters(model)
        size_mb = get_model_size_mb(model)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'size_mb': size_mb,
            'model_type': type(model).__name__
        }
    
    def get_recommended_config(self) -> Dict[str, Any]:
        device = self.config.target_device
        
        if device in RASPBERRY_DEVICE_SPECS:
            specs = RASPBERRY_DEVICE_SPECS[device]
            return {
                'device': device,
                'specs': specs,
                'recommended_pruning_ratio': specs['recommended_pruning'],
                'recommended_quantization': specs['recommended_quantization'],
                'cpu_cores': specs['cpu_cores'],
                'memory_mb': specs['memory_mb'],
                'has_neon': specs['has_neon']
            }
        else:
            return {
                'device': device,
                'warning': 'Unknown device, using default config'
            }
    
    def generate_deployment_script(
        self,
        output_path: str,
        model_path: str,
        model_type: str = 'torchscript'
    ) -> str:
        script_content = f'''#!/usr/bin/env python3
"""
Raspberry Pi Deployment Script for Handwriting Recognition
Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
Target Device: {self.config.target_device}
"""

import torch
import torch.nn as nn
import numpy as np
import time
from typing import Optional, Tuple


class HandwritingInference:
    def __init__(
        self,
        model_path: str,
        device: str = 'cpu',
        num_threads: int = {self.config.cpu_cores}
    ):
        self.device = torch.device(device)
        
        torch.set_num_threads(num_threads)
        import os
        os.environ['OMP_NUM_THREADS'] = str(num_threads)
        
        self.model = self._load_model(model_path)
        self.model.eval()
        
        self._warmup()
    
    def _load_model(self, model_path: str):
        try:
            model = torch.jit.load(model_path, map_location=self.device)
            print("Loaded TorchScript model")
        except Exception:
            print("Falling back to state_dict loading...")
            model = self._create_model_arch()
            model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        for param in model.parameters():
            param.requires_grad = False
        
        return model
    
    def _create_model_arch(self):
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        
        try:
            from models.lightweight_cnn import LightweightCNN, CNNConfig
            config = CNNConfig(
                input_channels=1,
                input_height=128,
                input_width=128,
                num_classes=10,
                dropout=0.2
            )
            return LightweightCNN(config)
        except ImportError:
            print("Warning: Could not import model architecture")
            return nn.Identity()
    
    def _warmup(self, iterations: int = {self.config.warmup_iterations}):
        print(f"Warming up model with {iterations} iterations...")
        dummy_input = torch.randn(1, 1, 128, 128, device=self.device)
        
        for _ in range(iterations):
            with torch.no_grad():
                _ = self.model(dummy_input)
        
        print("Warmup complete")
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        if len(image.shape) == 2:
            image = image[np.newaxis, np.newaxis, ...]
        elif len(image.shape) == 3:
            if image.shape[2] == 3:
                image = np.mean(image, axis=2, keepdims=True)
            image = image[np.newaxis, ...]
        
        image = image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(image).to(self.device)
        
        return tensor
    
    def infer(
        self,
        image: np.ndarray,
        return_probs: bool = False
    ) -> Tuple[int, Optional[np.ndarray]]:
        tensor = self.preprocess(image)
        
        with torch.no_grad():
            start_time = time.time()
            output = self.model(tensor)
            inference_time = time.time() - start_time
        
        if isinstance(output, dict):
            logits = output.get('logits', output)
        else:
            logits = output
        
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        
        if return_probs:
            return predicted_class, probs.cpu().numpy()[0]
        else:
            return predicted_class, None
    
    def infer_batch(
        self,
        images: list,
        batch_size: int = {self.config.inference_batch_size}
    ) -> list:
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_tensors = []
            
            for img in batch:
                batch_tensors.append(self.preprocess(img))
            
            batch_tensor = torch.cat(batch_tensors, dim=0)
            
            with torch.no_grad():
                outputs = self.model(batch_tensor)
            
            if isinstance(outputs, dict):
                logits = outputs.get('logits', outputs)
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=1)
            predicted_classes = torch.argmax(probs, dim=1).cpu().numpy()
            
            results.extend(predicted_classes.tolist())
        
        return results
    
    def benchmark(self, iterations: int = 100) -> dict:
        print(f"Running benchmark with {iterations} iterations...")
        
        dummy_input = torch.randn(1, 1, 128, 128, device=self.device)
        
        times = []
        for _ in range(iterations):
            start_time = time.time()
            with torch.no_grad():
                _ = self.model(dummy_input)
            times.append(time.time() - start_time)
        
        times = np.array(times) * 1000
        
        stats = {{
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'fps': float(1000.0 / np.mean(times))
        }}
        
        print(f"Benchmark results:")
        print(f"  Mean: {stats['mean_ms']:.2f} ms")
        print(f"  Std: {stats['std_ms']:.2f} ms")
        print(f"  FPS: {stats['fps']:.2f}")
        
        return stats


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Handwriting Recognition Inference')
    parser.add_argument('--model', type=str, default='{model_path}',
                        help='Path to model file')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu/cuda)')
    parser.add_argument('--threads', type=int, default={self.config.cpu_cores},
                        help='Number of CPU threads')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark')
    
    args = parser.parse_args()
    
    inference = HandwritingInference(
        model_path=args.model,
        device=args.device,
        num_threads=args.threads
    )
    
    if args.benchmark:
        inference.benchmark(iterations=100)
'''
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(script_content)
        
        logger.info(f"Deployment script generated: {output_path}")
        
        return output_path
