import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass
import copy

from ..utils.logger import get_logger
from ..utils.metrics import calculate_metrics, MetricTracker


@dataclass
class TransferLearningConfig:
    freeze_layers: int = 3
    fine_tune_epochs: int = 5
    initial_lr: float = 0.001
    fine_tune_lr: float = 0.0001
    lr_scheduler: bool = True
    early_stopping_patience: int = 3
    weight_decay: float = 0.0001
    momentum: float = 0.9


class TransferLearningManager:
    def __init__(
        self,
        model: nn.Module,
        config: Optional[TransferLearningConfig] = None,
        device: str = 'cpu'
    ):
        self.model = model
        self.config = config or TransferLearningConfig()
        self.device = device
        self.logger = get_logger("TransferLearning")
        
        self.original_state_dict = copy.deepcopy(model.state_dict())
        self.frozen_layers: List[str] = []
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def freeze_layers(self, num_layers: Optional[int] = None) -> int:
        num_layers = num_layers or self.config.freeze_layers
        
        frozen_count = 0
        self.frozen_layers = []
        
        modules_list = list(self.model.named_modules())
        
        conv_and_linear_layers = []
        for name, module in modules_list:
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.LSTM, nn.GRU)):
                conv_and_linear_layers.append((name, module))
        
        layers_to_freeze = conv_and_linear_layers[:num_layers]
        
        for name, module in layers_to_freeze:
            for param in module.parameters():
                param.requires_grad = False
            self.frozen_layers.append(name)
            frozen_count += 1
        
        self.logger.info(f"Frozen {frozen_count} layers: {self.frozen_layers}")
        
        return frozen_count
    
    def unfreeze_all_layers(self):
        for param in self.model.parameters():
            param.requires_grad = True
        
        self.frozen_layers = []
        self.logger.info("Unfrozen all layers")
    
    def unfreeze_specific_layers(self, layer_names: List[str]):
        for name, module in self.model.named_modules():
            if any(layer_name in name for layer_name in layer_names):
                for param in module.parameters():
                    param.requires_grad = True
                if name in self.frozen_layers:
                    self.frozen_layers.remove(name)
        
        self.logger.info(f"Unfrozen layers matching: {layer_names}")
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def get_optimizer(self, is_fine_tuning: bool = False) -> optim.Optimizer:
        lr = self.config.fine_tune_lr if is_fine_tuning else self.config.initial_lr
        
        trainable_params = self.get_trainable_params()
        
        optimizer = optim.SGD(
            trainable_params,
            lr=lr,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay
        )
        
        return optimizer
    
    def get_scheduler(
        self,
        optimizer: optim.Optimizer,
        total_epochs: int
    ) -> optim.lr_scheduler._LRScheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
        return scheduler
    
    def train_with_frozen_layers(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, Any]:
        epochs = epochs or self.config.fine_tune_epochs
        
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        self.freeze_layers()
        self.model = self.model.to(self.device)
        
        optimizer = self.get_optimizer(is_fine_tuning=False)
        scheduler = self.get_scheduler(optimizer, epochs) if self.config.lr_scheduler else None
        
        best_val_loss = float('inf')
        early_stopping_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            train_loss, train_acc = self._train_one_epoch(
                train_loader, optimizer, criterion
            )
            
            val_loss = 0.0
            val_acc = 0.0
            
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader, criterion)
            
            if scheduler is not None:
                scheduler.step()
            
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            if val_loader is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    early_stopping_counter = 0
                    best_model_state = copy.deepcopy(self.model.state_dict())
                else:
                    early_stopping_counter += 1
                
                if early_stopping_counter >= self.config.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            
            self.logger.info(
                f"Frozen Training - Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return {
            'history': self.training_history,
            'best_val_loss': best_val_loss,
            'frozen_layers': self.frozen_layers
        }
    
    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        criterion: Optional[nn.Module] = None,
        unfreeze_all: bool = True
    ) -> Dict[str, Any]:
        epochs = epochs or self.config.fine_tune_epochs
        
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        if unfreeze_all:
            self.unfreeze_all_layers()
        
        self.model = self.model.to(self.device)
        
        optimizer = self.get_optimizer(is_fine_tuning=True)
        scheduler = self.get_scheduler(optimizer, epochs) if self.config.lr_scheduler else None
        
        best_val_loss = float('inf')
        early_stopping_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            train_loss, train_acc = self._train_one_epoch(
                train_loader, optimizer, criterion
            )
            
            val_loss = 0.0
            val_acc = 0.0
            
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader, criterion)
            
            if scheduler is not None:
                scheduler.step()
            
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            if val_loader is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    early_stopping_counter = 0
                    best_model_state = copy.deepcopy(self.model.state_dict())
                else:
                    early_stopping_counter += 1
                
                if early_stopping_counter >= self.config.early_stopping_patience:
                    self.logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            
            self.logger.info(
                f"Fine Tuning - Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return {
            'history': self.training_history,
            'best_val_loss': best_val_loss
        }
    
    def _train_one_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        self.model.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(self.device)
            target = target.to(self.device)
            
            optimizer.zero_grad()
            
            output = self.model(data)
            
            if isinstance(output, dict):
                output = output.get('logits', output)
            
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * data.size(0)
            
            if output.dim() > 1:
                preds = output.argmax(dim=1)
            else:
                preds = (output > 0.5).long()
            
            total_correct += (preds == target).sum().item()
            total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    def _validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                
                output = self.model(data)
                
                if isinstance(output, dict):
                    output = output.get('logits', output)
                
                loss = criterion(output, target)
                
                total_loss += loss.item() * data.size(0)
                
                if output.dim() > 1:
                    preds = output.argmax(dim=1)
                else:
                    preds = (output > 0.5).long()
                
                total_correct += (preds == target).sum().item()
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    def get_model(self) -> nn.Module:
        return self.model
    
    def reset_to_original(self):
        self.model.load_state_dict(self.original_state_dict)
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        self.frozen_layers = []
        self.logger.info("Model reset to original state")
    
    def extract_features(self, data_loader: DataLoader) -> torch.Tensor:
        self.model.eval()
        
        all_features = []
        
        with torch.no_grad():
            for data, _ in data_loader:
                data = data.to(self.device)
                
                if hasattr(self.model, 'get_features'):
                    features = self.model.get_features(data)
                else:
                    output = self.model(data)
                    if isinstance(output, dict):
                        features = output.get('features', output)
                    else:
                        features = output
                
                all_features.append(features.cpu())
        
        return torch.cat(all_features, dim=0)


class LayerwiseLearningRate:
    def __init__(
        self,
        model: nn.Module,
        base_lr: float = 0.001,
        lr_decay: float = 0.1
    ):
        self.model = model
        self.base_lr = base_lr
        self.lr_decay = lr_decay
    
    def get_param_groups(self) -> List[Dict[str, Any]]:
        param_groups = []
        
        modules_list = list(self.model.named_modules())
        conv_and_linear_layers = []
        
        for name, module in modules_list:
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.LSTM, nn.GRU)):
                conv_and_linear_layers.append((name, module))
        
        num_layers = len(conv_and_linear_layers)
        
        for i, (name, module) in enumerate(reversed(conv_and_linear_layers)):
            layer_lr = self.base_lr * (self.lr_decay ** i)
            
            param_groups.append({
                'params': list(module.parameters()),
                'lr': layer_lr,
                'name': name
            })
        
        other_params = []
        used_params = set()
        for group in param_groups:
            used_params.update(id(p) for p in group['params'])
        
        for name, param in self.model.named_parameters():
            if id(param) not in used_params:
                other_params.append(param)
        
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': self.base_lr,
                'name': 'other_params'
            })
        
        return param_groups
