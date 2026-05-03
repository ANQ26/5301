import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import copy


@dataclass
class PruningConfig:
    pruning_ratio: float = 0.5
    importance_type: str = 'l1'
    iterative: bool = True
    num_iterations: int = 3
    reinitialize: bool = False


@dataclass
class QuantizationConfig:
    quant_type: str = 'dynamic'
    dtype: str = 'qint8'
    quantize_weights: bool = True
    quantize_activations: bool = True


class ModelPruner:
    def __init__(self, config: Optional[PruningConfig] = None):
        self.config = config or PruningConfig()
    
    def prune_model(
        self,
        model: nn.Module,
        train_func: Optional[Any] = None,
        val_func: Optional[Any] = None
    ) -> nn.Module:
        if self.config.iterative:
            return self._iterative_pruning(model, train_func, val_func)
        else:
            return self._single_prune_once(model)
    
    def _single_prune_once(self, model: nn.Module) -> nn.Module:
        pruned_model = copy.deepcopy(model)
        
        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                self._prune_module(module, self.config.pruning_ratio)
        
        self._remove_reparametrization(pruned_model)
        
        return pruned_model
    
    def _iterative_pruning(
        self,
        model: nn.Module,
        train_func: Optional[Any] = None,
        val_func: Optional[Any] = None
    ) -> nn.Module:
        pruned_model = copy.deepcopy(model)
        
        per_iteration_ratio = 1.0 - (1.0 - self.config.pruning_ratio) ** (1.0 / self.config.num_iterations)
        
        for iteration in range(self.config.num_iterations):
            for name, module in pruned_model.named_modules():
                if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                    self._prune_module(module, per_iteration_ratio)
            
            self._remove_reparametrization(pruned_model)
            
            if train_func is not None:
                train_func(pruned_model)
            
            if val_func is not None:
                val_func(pruned_model)
        
        return pruned_model
    
    def _prune_module(self, module: nn.Module, pruning_ratio: float):
        import torch.nn.utils.prune as prune
        
        if isinstance(module, nn.Conv2d):
            if self.config.importance_type == 'l1':
                prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
            elif self.config.importance_type == 'random':
                prune.random_unstructured(module, name='weight', amount=pruning_ratio)
            elif self.config.importance_type == 'ln':
                prune.ln_structured(module, name='weight', amount=pruning_ratio, n=2, dim=0)
        
        elif isinstance(module, nn.Linear):
            if self.config.importance_type == 'l1':
                prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
            elif self.config.importance_type == 'random':
                prune.random_unstructured(module, name='weight', amount=pruning_ratio)
    
    def _remove_reparametrization(self, model: nn.Module):
        import torch.nn.utils.prune as prune
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                try:
                    prune.remove(module, 'weight')
                except ValueError:
                    pass
    
    def get_pruning_stats(self, model: nn.Module) -> Dict[str, float]:
        total_params = 0
        pruned_params = 0
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                if hasattr(module, 'weight_mask'):
                    total_params += module.weight_mask.numel()
                    pruned_params += (module.weight_mask == 0).sum().item()
                else:
                    total_params += module.weight.numel()
        
        pruning_rate = pruned_params / total_params if total_params > 0 else 0.0
        
        return {
            'total_params': total_params,
            'pruned_params': pruned_params,
            'remaining_params': total_params - pruned_params,
            'pruning_rate': pruning_rate
        }
    
    def fine_tune_pruned_model(
        self,
        model: nn.Module,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 5,
        device: str = 'cpu'
    ) -> nn.Module:
        model = model.to(device)
        model.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            for data, target in train_loader:
                data = data.to(device)
                target = target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
        
        return model


class ModelQuantizer:
    def __init__(self, config: Optional[QuantizationConfig] = None):
        self.config = config or QuantizationConfig()
    
    def quantize_dynamic(
        self,
        model: nn.Module,
        qconfig_spec: Optional[Dict] = None
    ) -> nn.Module:
        if qconfig_spec is None:
            qconfig_spec = {
                nn.Linear: torch.ao.quantization.default_dynamic_qconfig,
                nn.LSTM: torch.ao.quantization.default_dynamic_qconfig,
                nn.GRU: torch.ao.quantization.default_dynamic_qconfig
            }
        
        quantized_model = torch.ao.quantization.quantize_dynamic(
            model,
            qconfig_spec=qconfig_spec,
            dtype=torch.qint8 if self.config.dtype == 'qint8' else torch.quint8
        )
        
        return quantized_model
    
    def quantize_static(
        self,
        model: nn.Module,
        calibration_loader: Any,
        device: str = 'cpu'
    ) -> nn.Module:
        model = copy.deepcopy(model)
        model.eval()
        model = model.to(device)
        
        model.qconfig = torch.ao.quantization.get_default_qconfig('x86')
        torch.ao.quantization.prepare(model, inplace=True)
        
        with torch.no_grad():
            for data, _ in calibration_loader:
                data = data.to(device)
                model(data)
        
        quantized_model = torch.ao.quantization.convert(model, inplace=False)
        
        return quantized_model
    
    def quantize_qat(
        self,
        model: nn.Module,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 5,
        device: str = 'cpu'
    ) -> nn.Module:
        model = copy.deepcopy(model)
        model.train()
        model = model.to(device)
        
        model.qconfig = torch.ao.quantization.get_default_qat_qconfig('x86')
        torch.ao.quantization.prepare_qat(model, inplace=True)
        
        for epoch in range(epochs):
            total_loss = 0.0
            for data, target in train_loader:
                data = data.to(device)
                target = target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
        
        model.eval()
        quantized_model = torch.ao.quantization.convert(model.eval(), inplace=False)
        
        return quantized_model
    
    def get_quantization_stats(self, model: nn.Module) -> Dict[str, Any]:
        stats = {
            'original_size_mb': 0.0,
            'quantized_size_mb': 0.0,
            'compression_ratio': 0.0,
            'quantized_layers': []
        }
        
        original_params = 0
        quantized_params = 0
        
        for name, module in model.named_modules():
            if hasattr(module, 'weight'):
                if hasattr(module.weight, 'dtype') and module.weight.dtype in [torch.qint8, torch.quint8]:
                    quantized_params += module.weight.numel()
                    stats['quantized_layers'].append(name)
                else:
                    original_params += module.weight.numel()
        
        stats['original_size_mb'] = original_params * 4 / (1024 ** 2)
        stats['quantized_size_mb'] = quantized_params * 1 / (1024 ** 2)
        
        total_size = stats['original_size_mb'] + stats['quantized_size_mb']
        if total_size > 0:
            stats['compression_ratio'] = stats['original_size_mb'] / total_size
        
        return stats


class KnowledgeDistiller:
    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        temperature: float = 3.0,
        alpha: float = 0.7
    ):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.temperature = temperature
        self.alpha = alpha
        
        self.teacher_model.eval()
    
    def distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module
    ) -> torch.Tensor:
        soft_loss = nn.KLDivLoss(reduction='batchmean')(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1)
        ) * (self.temperature ** 2)
        
        hard_loss = criterion(student_logits, target)
        
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss
    
    def train_student(
        self,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 10,
        device: str = 'cpu'
    ) -> nn.Module:
        self.teacher_model = self.teacher_model.to(device)
        self.student_model = self.student_model.to(device)
        
        self.student_model.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            
            for data, target in train_loader:
                data = data.to(device)
                target = target.to(device)
                
                with torch.no_grad():
                    teacher_output = self.teacher_model(data)
                    if isinstance(teacher_output, dict):
                        teacher_logits = teacher_output.get('logits', teacher_output)
                    else:
                        teacher_logits = teacher_output
                
                optimizer.zero_grad()
                
                student_output = self.student_model(data)
                if isinstance(student_output, dict):
                    student_logits = student_output.get('logits', student_output)
                else:
                    student_logits = student_output
                
                loss = self.distillation_loss(
                    student_logits, teacher_logits, target, criterion
                )
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
        
        return self.student_model
    
    def feature_distillation_loss(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor
    ) -> torch.Tensor:
        return F.mse_loss(student_features, teacher_features)


def get_model_size_mb(model: nn.Module) -> float:
    total_params = sum(p.numel() for p in model.parameters())
    return total_params * 4 / (1024 ** 2)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def create_smaller_model(
    model: nn.Module,
    reduction_factor: float = 0.5
) -> nn.Module:
    from .lightweight_cnn import LightweightCNN, CNNConfig
    from .lstm_model import LSTMModel, LSTMConfig
    
    if isinstance(model, LightweightCNN):
        original_config = model.config
        new_config = CNNConfig(
            input_channels=original_config.input_channels,
            input_height=original_config.input_height,
            input_width=original_config.input_width,
            num_classes=original_config.num_classes,
            dropout=original_config.dropout
        )
        return LightweightCNN(new_config)
    
    elif isinstance(model, LSTMModel):
        original_config = model.config
        new_config = LSTMConfig(
            input_size=original_config.input_size,
            hidden_size=int(original_config.hidden_size * reduction_factor),
            num_layers=max(1, int(original_config.num_layers - 1)),
            num_classes=original_config.num_classes,
            dropout=original_config.dropout,
            bidirectional=original_config.bidirectional,
            use_attention=original_config.use_attention
        )
        return LSTMModel(new_config)
    
    else:
        return copy.deepcopy(model)
