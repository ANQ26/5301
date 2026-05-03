import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import os
import sys
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class ConversionConfig:
    input_shape: Tuple[int, ...] = (1, 1, 128, 128)
    output_names: List[str] = None
    input_names: List[str] = None
    opset_version: int = 11
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None
    do_constant_folding: bool = True
    export_params: bool = True
    verbose: bool = False
    optimize: bool = True
    quantize: bool = False
    quantize_type: str = 'uint8'


class ModelConverter:
    def __init__(self, config: Optional[ConversionConfig] = None):
        self.config = config or ConversionConfig()
        
        if self.config.input_names is None:
            self.config.input_names = ['input']
        if self.config.output_names is None:
            self.config.output_names = ['output']
        
        self._onnx_available = self._check_onnx()
        self._tflite_available = self._check_tflite()
        self._ncnn_available = self._check_ncnn()
    
    def _check_onnx(self) -> bool:
        try:
            import onnx
            self._onnx = onnx
            return True
        except ImportError:
            logger.warning("ONNX not available. Install with: pip install onnx")
            return False
    
    def _check_tflite(self) -> bool:
        try:
            import tensorflow as tf
            self._tf = tf
            return True
        except ImportError:
            logger.warning("TensorFlow not available for TFLite conversion")
            return False
    
    def _check_ncnn(self) -> bool:
        try:
            import ncnn
            self._ncnn = ncnn
            return True
        except ImportError:
            logger.warning("NCNN not available")
            return False
    
    def to_onnx(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: Optional[torch.Tensor] = None,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None
    ) -> str:
        if not self._onnx_available:
            raise RuntimeError("ONNX is not available")
        
        model = copy.deepcopy(model)
        model.eval()
        
        if dummy_input is None:
            dummy_input = torch.randn(*self.config.input_shape)
        
        input_names = input_names or self.config.input_names
        output_names = output_names or self.config.output_names
        dynamic_axes = dynamic_axes or self.config.dynamic_axes
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=self.config.opset_version,
            do_constant_folding=self.config.do_constant_folding,
            export_params=self.config.export_params,
            verbose=self.config.verbose
        )
        
        if self.config.optimize:
            self._optimize_onnx(output_path)
        
        logger.info(f"Model exported to ONNX: {output_path}")
        
        return output_path
    
    def _optimize_onnx(self, model_path: str):
        try:
            import onnxoptimizer
            
            model = self._onnx.load(model_path)
            
            passes = [
                'eliminate_unused_initializer',
                'eliminate_identity',
                'eliminate_nop_dropout',
                'eliminate_nop_monotone_argmax',
                'eliminate_nop_pad',
                'fuse_consecutive_concats',
                'fuse_consecutive_log_softmax',
                'fuse_consecutive_reduce_unsqueeze',
                'fuse_consecutive_squeezes',
                'fuse_consecutive_transposes',
                'fuse_matmul_add_bias_into_gemm',
                'fuse_transpose_into_gemm',
                'nop',
            ]
            
            optimized_model = onnxoptimizer.optimize(model, passes)
            self._onnx.save(optimized_model, model_path)
            
            logger.info("ONNX model optimized")
        except ImportError:
            logger.warning("onnxoptimizer not available, skipping optimization")
    
    def to_tflite(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: Optional[torch.Tensor] = None,
        quantize: bool = False,
        representative_dataset: Optional[List[np.ndarray]] = None
    ) -> str:
        if not self._tflite_available:
            raise RuntimeError("TensorFlow is not available for TFLite conversion")
        
        onnx_path = output_path + '.onnx'
        self.to_onnx(model, onnx_path, dummy_input)
        
        try:
            import onnx2tf
            
            tf_model_path = output_path + '_tf'
            onnx2tf.convert(
                input_onnx_file_path=onnx_path,
                output_folder_path=tf_model_path,
                output_integer_quantized_tflite=quantize,
                verbosity='error'
            )
            
            tflite_files = [f for f in os.listdir(tf_model_path) if f.endswith('.tflite')]
            if tflite_files:
                import shutil
                shutil.copy2(
                    os.path.join(tf_model_path, tflite_files[0]),
                    output_path
                )
                shutil.rmtree(tf_model_path, ignore_errors=True)
            else:
                raise RuntimeError("TFLite conversion failed")
        
        except ImportError:
            logger.warning("onnx2tf not available, trying alternative approach")
            tflite_model = self._convert_tf_direct(model, dummy_input, quantize, representative_dataset)
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
        
        if os.path.exists(onnx_path):
            os.remove(onnx_path)
        
        logger.info(f"Model exported to TFLite: {output_path}")
        
        return output_path
    
    def _convert_tf_direct(
        self,
        model: nn.Module,
        dummy_input: Optional[torch.Tensor],
        quantize: bool,
        representative_dataset: Optional[List[np.ndarray]]
    ) -> bytes:
        tf = self._tf
        
        class TfWrapper(tf.keras.Model):
            def __init__(self, pt_model):
                super().__init__()
                self.pt_model = pt_model
                self.pt_model.eval()
            
            @tf.function(input_signature=[tf.TensorSpec(shape=[None, 1, 128, 128], dtype=tf.float32)])
            def call(self, inputs):
                numpy_input = inputs.numpy()
                torch_input = torch.from_numpy(numpy_input)
                
                with torch.no_grad():
                    output = self.pt_model(torch_input)
                    if isinstance(output, dict):
                        output = output.get('logits', output)
                
                return tf.convert_to_tensor(output.cpu().numpy())
        
        tf_model = TfWrapper(model)
        
        if dummy_input is None:
            dummy_input = tf.random.normal([1, 1, 128, 128])
        
        converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
        
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            if representative_dataset is not None:
                def representative_data_gen():
                    for data in representative_dataset:
                        if len(data.shape) == 3:
                            data = data[np.newaxis, ...]
                        yield [data.astype(np.float32)]
                
                converter.representative_dataset = representative_data_gen
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.uint8
                converter.inference_output_type = tf.uint8
        
        tflite_model = converter.convert()
        
        return tflite_model
    
    def to_ncnn(
        self,
        model: nn.Module,
        output_param_path: str,
        output_bin_path: str,
        dummy_input: Optional[torch.Tensor] = None
    ) -> Tuple[str, str]:
        onnx_path = output_param_path + '.onnx'
        self.to_onnx(model, onnx_path, dummy_input)
        
        try:
            import onnx2ncnn
            
            onnx2ncnn.convert(
                onnx_path,
                output_param_path,
                output_bin_path
            )
            
            logger.info(f"Model exported to NCNN: {output_param_path}, {output_bin_path}")
            
        except ImportError:
            logger.warning("onnx2ncnn not available. Using alternative approach.")
            self._ncnn_from_onnx(onnx_path, output_param_path, output_bin_path)
        
        if os.path.exists(onnx_path):
            os.remove(onnx_path)
        
        return output_param_path, output_bin_path
    
    def _ncnn_from_onnx(
        self,
        onnx_path: str,
        param_path: str,
        bin_path: str
    ):
        logger.warning(
            "Automatic NCNN conversion requires onnx2ncnn tool. "
            f"Please run: onnx2ncnn {onnx_path} {param_path} {bin_path}"
        )
    
    def to_torchscript(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: Optional[torch.Tensor] = None,
        method: str = 'trace'
    ) -> str:
        model = copy.deepcopy(model)
        model.eval()
        
        if dummy_input is None:
            dummy_input = torch.randn(*self.config.input_shape)
        
        if method == 'trace':
            traced_model = torch.jit.trace(model, dummy_input)
        elif method == 'script':
            traced_model = torch.jit.script(model)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        traced_model.save(output_path)
        
        logger.info(f"Model exported to TorchScript: {output_path}")
        
        return output_path
    
    def optimize_for_mobile(
        self,
        model: nn.Module,
        quantization: bool = True,
        pruning: bool = True,
        pruning_ratio: float = 0.5
    ) -> nn.Module:
        from models.model_utils import ModelQuantizer, ModelPruner, QuantizationConfig, PruningConfig
        
        optimized_model = copy.deepcopy(model)
        
        if pruning:
            pruner = ModelPruner(PruningConfig(pruning_ratio=pruning_ratio))
            optimized_model = pruner.prune_model(optimized_model)
            logger.info(f"Model pruned with ratio {pruning_ratio}")
        
        if quantization:
            quantizer = ModelQuantizer(QuantizationConfig(quant_type='dynamic'))
            optimized_model = quantizer.quantize_dynamic(optimized_model)
            logger.info("Model quantized dynamically")
        
        return optimized_model
    
    def get_conversion_info(self, model: nn.Module) -> Dict[str, Any]:
        from models.model_utils import get_model_size_mb, count_parameters
        
        total_params, trainable_params = count_parameters(model)
        size_mb = get_model_size_mb(model)
        
        info = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'size_mb': size_mb,
            'available_formats': {
                'onnx': self._onnx_available,
                'tflite': self._tflite_available,
                'ncnn': self._ncnn_available,
                'torchscript': True
            },
            'recommended_formats': []
        }
        
        if total_params < 1_000_000:
            info['recommended_formats'].extend(['tflite', 'ncnn'])
        elif total_params < 10_000_000:
            info['recommended_formats'].extend(['onnx', 'torchscript'])
        else:
            info['recommended_formats'].append('torchscript')
        
        return info
    
    def convert_all_formats(
        self,
        model: nn.Module,
        output_dir: str,
        model_name: str = 'model',
        dummy_input: Optional[torch.Tensor] = None
    ) -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        
        converted_paths = {}
        
        converted_paths['torchscript'] = self.to_torchscript(
            model,
            os.path.join(output_dir, f'{model_name}.pt'),
            dummy_input
        )
        
        if self._onnx_available:
            try:
                converted_paths['onnx'] = self.to_onnx(
                    model,
                    os.path.join(output_dir, f'{model_name}.onnx'),
                    dummy_input
                )
            except Exception as e:
                logger.error(f"ONNX conversion failed: {e}")
        
        if self._tflite_available:
            try:
                converted_paths['tflite'] = self.to_tflite(
                    model,
                    os.path.join(output_dir, f'{model_name}.tflite'),
                    dummy_input
                )
            except Exception as e:
                logger.error(f"TFLite conversion failed: {e}")
        
        if self._ncnn_available:
            try:
                param_path, bin_path = self.to_ncnn(
                    model,
                    os.path.join(output_dir, f'{model_name}.param'),
                    os.path.join(output_dir, f'{model_name}.bin'),
                    dummy_input
                )
                converted_paths['ncnn_param'] = param_path
                converted_paths['ncnn_bin'] = bin_path
            except Exception as e:
                logger.error(f"NCNN conversion failed: {e}")
        
        return converted_paths
