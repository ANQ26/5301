import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, Optional, Tuple, List
import copy
from abc import ABC, abstractmethod

from ..utils.logger import get_logger
from ..utils.metrics import calculate_metrics, MetricTracker


class FederatedClient:
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str = 'cpu'
    ):
        self.client_id = client_id
        self.device = device
        self.config = config or {}
        self.logger = get_logger(f"Client-{client_id}")
        
        self.global_model = copy.deepcopy(model)
        self.local_model = copy.deepcopy(model)
        
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        self._setup_data_loaders()
        self._setup_optimizer()
        self._setup_criterion()
        
        self.round_counter = 0
        self.train_history: List[Dict[str, Any]] = []
        self.val_history: List[Dict[str, Any]] = []
    
    def _setup_data_loaders(self):
        batch_size = self.config.get('batch_size', 32)
        num_workers = self.config.get('num_workers', 4)
        pin_memory = self.config.get('pin_memory', True)
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
        else:
            self.val_loader = None
    
    def _setup_optimizer(self):
        lr = self.config.get('learning_rate', 0.001)
        momentum = self.config.get('momentum', 0.9)
        weight_decay = self.config.get('weight_decay', 0.0001)
        
        optimizer_type = self.config.get('optimizer', 'sgd')
        
        if optimizer_type.lower() == 'sgd':
            self.optimizer = optim.SGD(
                self.local_model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'adam':
            self.optimizer = optim.Adam(
                self.local_model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            self.optimizer = optim.SGD(
                self.local_model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay
            )
        
        scheduler_type = self.config.get('scheduler', None)
        if scheduler_type == 'cosine':
            epochs = self.config.get('local_epochs', 2)
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10, gamma=0.1
            )
        else:
            self.scheduler = None
    
    def _setup_criterion(self):
        criterion_type = self.config.get('criterion', 'cross_entropy')
        
        if criterion_type == 'cross_entropy':
            self.criterion = nn.CrossEntropyLoss()
        elif criterion_type == 'mse':
            self.criterion = nn.MSELoss()
        elif criterion_type == 'bce':
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def receive_global_model(self, global_model: nn.Module):
        self.global_model = copy.deepcopy(global_model)
        self.local_model = copy.deepcopy(global_model)
        
        self._setup_optimizer()
        self._setup_criterion()
        
        self.logger.info(f"Client {self.client_id} received updated global model")
    
    def train(self, local_epochs: Optional[int] = None) -> Dict[str, Any]:
        epochs = local_epochs or self.config.get('local_epochs', 2)
        
        self.local_model.to(self.device)
        self.local_model.train()
        
        metric_tracker = MetricTracker()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            batch_count = 0
            
            all_preds = []
            all_labels = []
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data = data.to(self.device)
                target = target.to(self.device)
                
                self.optimizer.zero_grad()
                
                output = self.local_model(data)
                
                if isinstance(output, dict):
                    output = output.get('logits', output)
                
                loss = self.criterion(output, target)
                
                if self.config.get('use_prox', False):
                    mu = self.config.get('prox_mu', 0.01)
                    prox_loss = self._compute_proximal_term()
                    loss += mu * prox_loss
                
                loss.backward()
                
                gradient_clip = self.config.get('gradient_clip', 1.0)
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.local_model.parameters(), gradient_clip
                    )
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                batch_count += 1
                
                if output.dim() > 1:
                    preds = output.argmax(dim=1)
                else:
                    preds = (output > 0.5).long()
                
                all_preds.append(preds.cpu())
                all_labels.append(target.cpu())
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            avg_loss = epoch_loss / batch_count if batch_count > 0 else 0.0
            
            all_preds_tensor = torch.cat(all_preds)
            all_labels_tensor = torch.cat(all_labels)
            
            metrics = calculate_metrics(all_labels_tensor, all_preds_tensor)
            metrics['loss'] = avg_loss
            
            metric_tracker.update(metrics, n=len(all_labels_tensor))
            
            self.logger.info(
                f"Client {self.client_id} - Epoch {epoch+1}/{epochs} - "
                f"Loss: {avg_loss:.4f}, Accuracy: {metrics['accuracy']:.4f}"
            )
        
        self.round_counter += 1
        
        train_results = metric_tracker.get_all()
        self.train_history.append(train_results)
        
        val_results = self.validate() if self.val_loader is not None else {}
        if val_results:
            self.val_history.append(val_results)
        
        return {
            'client_id': self.client_id,
            'num_samples': len(self.train_dataset),
            'train_metrics': train_results,
            'val_metrics': val_results,
            'local_epochs': epochs
        }
    
    def _compute_proximal_term(self) -> torch.Tensor:
        prox_loss = 0.0
        
        for local_param, global_param in zip(
            self.local_model.parameters(),
            self.global_model.parameters()
        ):
            if local_param.requires_grad:
                prox_loss += torch.norm(local_param - global_param) ** 2
        
        return prox_loss * 0.5
    
    def validate(self) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        
        self.local_model.eval()
        metric_tracker = MetricTracker()
        total_loss = 0.0
        batch_count = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                
                output = self.local_model(data)
                
                if isinstance(output, dict):
                    output = output.get('logits', output)
                
                loss = self.criterion(output, target)
                total_loss += loss.item()
                batch_count += 1
                
                if output.dim() > 1:
                    preds = output.argmax(dim=1)
                else:
                    preds = (output > 0.5).long()
                
                all_preds.append(preds.cpu())
                all_labels.append(target.cpu())
        
        avg_loss = total_loss / batch_count if batch_count > 0 else 0.0
        
        all_preds_tensor = torch.cat(all_preds)
        all_labels_tensor = torch.cat(all_labels)
        
        metrics = calculate_metrics(all_labels_tensor, all_preds_tensor)
        metrics['loss'] = avg_loss
        
        self.logger.info(
            f"Client {self.client_id} Validation - "
            f"Loss: {avg_loss:.4f}, Accuracy: {metrics['accuracy']:.4f}"
        )
        
        return metrics
    
    def get_local_model(self) -> nn.Module:
        return self.local_model
    
    def get_data_size(self) -> int:
        return len(self.train_dataset)
    
    def get_train_history(self) -> List[Dict[str, Any]]:
        return self.train_history
    
    def get_val_history(self) -> List[Dict[str, Any]]:
        return self.val_history
