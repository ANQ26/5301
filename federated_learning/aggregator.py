import torch
import torch.nn as nn
from typing import List, Dict, Optional, Any, Tuple
import copy
import numpy as np


class FederatedAggregator:
    def __init__(
        self,
        method: str = 'fedavg',
        secure_aggregation: bool = True,
        privacy_config: Optional[Dict[str, Any]] = None
    ):
        self.method = method.lower()
        self.secure_aggregation = secure_aggregation
        self.privacy_config = privacy_config or {}
        
        self._validate_method()
    
    def _validate_method(self):
        valid_methods = ['fedavg', 'fedprox', 'feddyn', 'fedadam', 'fedadagrad']
        if self.method not in valid_methods:
            raise ValueError(f"Unknown aggregation method: {self.method}. Valid methods: {valid_methods}")
    
    def aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: Optional[List[float]] = None,
        **kwargs
    ) -> nn.Module:
        if not client_models:
            return global_model
        
        if client_weights is None:
            client_weights = [1.0 / len(client_models)] * len(client_models)
        
        if self.secure_aggregation:
            client_models = self._apply_secure_aggregation(client_models)
        
        if self.method == 'fedavg':
            return self._fedavg_aggregate(global_model, client_models, client_weights)
        elif self.method == 'fedprox':
            return self._fedprox_aggregate(global_model, client_models, client_weights, kwargs.get('mu', 0.01))
        elif self.method == 'feddyn':
            return self._feddyn_aggregate(global_model, client_models, client_weights, kwargs.get('alpha', 0.01))
        elif self.method == 'fedadam':
            return self._fedadam_aggregate(global_model, client_models, client_weights)
        elif self.method == 'fedadagrad':
            return self._fedadagrad_aggregate(global_model, client_models, client_weights)
        else:
            return self._fedavg_aggregate(global_model, client_models, client_weights)
    
    def _fedavg_aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: List[float]
    ) -> nn.Module:
        global_dict = global_model.state_dict()
        
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key])
            for client_model, weight in zip(client_models, client_weights):
                client_dict = client_model.state_dict()
                global_dict[key] += client_dict[key] * weight
        
        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(global_dict)
        
        return aggregated_model
    
    def _fedprox_aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: List[float],
        mu: float
    ) -> nn.Module:
        global_dict = global_model.state_dict()
        
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key])
            for client_model, weight in zip(client_models, client_weights):
                client_dict = client_model.state_dict()
                prox_term = mu * (client_dict[key] - global_dict[key])
                global_dict[key] += (client_dict[key] - prox_term) * weight
        
        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(global_dict)
        
        return aggregated_model
    
    def _feddyn_aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: List[float],
        alpha: float
    ) -> nn.Module:
        global_dict = global_model.state_dict()
        
        for key in global_dict.keys():
            global_dict[key] = torch.zeros_like(global_dict[key])
            for client_model, weight in zip(client_models, client_weights):
                client_dict = client_model.state_dict()
                dyn_term = alpha * (client_dict[key] - global_dict[key])
                global_dict[key] += (client_dict[key] + dyn_term) * weight
        
        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(global_dict)
        
        return aggregated_model
    
    def _fedadam_aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: List[float]
    ) -> nn.Module:
        if not hasattr(self, '_adam_m'):
            self._adam_m = {}
            self._adam_v = {}
            self._adam_t = 0
        
        self._adam_t += 1
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        
        global_dict = global_model.state_dict()
        updates = {}
        
        for key in global_dict.keys():
            updates[key] = torch.zeros_like(global_dict[key])
            for client_model, weight in zip(client_models, client_weights):
                client_dict = client_model.state_dict()
                updates[key] += (client_dict[key] - global_dict[key]) * weight
        
        for key in global_dict.keys():
            if key not in self._adam_m:
                self._adam_m[key] = torch.zeros_like(global_dict[key])
                self._adam_v[key] = torch.zeros_like(global_dict[key])
            
            self._adam_m[key] = beta1 * self._adam_m[key] + (1 - beta1) * updates[key]
            self._adam_v[key] = beta2 * self._adam_v[key] + (1 - beta2) * (updates[key] ** 2)
            
            m_hat = self._adam_m[key] / (1 - beta1 ** self._adam_t)
            v_hat = self._adam_v[key] / (1 - beta2 ** self._adam_t)
            
            global_dict[key] = global_dict[key] + m_hat / (torch.sqrt(v_hat) + epsilon)
        
        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(global_dict)
        
        return aggregated_model
    
    def _fedadagrad_aggregate(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        client_weights: List[float]
    ) -> nn.Module:
        if not hasattr(self, '_adagrad_g'):
            self._adagrad_g = {}
        
        epsilon = 1e-8
        
        global_dict = global_model.state_dict()
        updates = {}
        
        for key in global_dict.keys():
            updates[key] = torch.zeros_like(global_dict[key])
            for client_model, weight in zip(client_models, client_weights):
                client_dict = client_model.state_dict()
                updates[key] += (client_dict[key] - global_dict[key]) * weight
        
        for key in global_dict.keys():
            if key not in self._adagrad_g:
                self._adagrad_g[key] = torch.zeros_like(global_dict[key])
            
            self._adagrad_g[key] += updates[key] ** 2
            
            global_dict[key] = global_dict[key] + updates[key] / (torch.sqrt(self._adagrad_g[key]) + epsilon)
        
        aggregated_model = copy.deepcopy(global_model)
        aggregated_model.load_state_dict(global_dict)
        
        return aggregated_model
    
    def _apply_secure_aggregation(
        self,
        client_models: List[nn.Module]
    ) -> List[nn.Module]:
        if not self.privacy_config.get('add_noise', True):
            return client_models
        
        noise_multiplier = self.privacy_config.get('noise_multiplier', 0.1)
        
        secured_models = []
        for model in client_models:
            secured_model = copy.deepcopy(model)
            for param in secured_model.parameters():
                if param.requires_grad:
                    noise = torch.normal(
                        0, noise_multiplier * param.data.std(),
                        param.data.shape, device=param.data.device
                    )
                    param.data.add_(noise)
            secured_models.append(secured_model)
        
        return secured_models
    
    def compute_update_difference(
        self,
        global_model: nn.Module,
        client_model: nn.Module
    ) -> Dict[str, torch.Tensor]:
        global_dict = global_model.state_dict()
        client_dict = client_model.state_dict()
        
        differences = {}
        for key in global_dict.keys():
            differences[key] = client_dict[key] - global_dict[key]
        
        return differences
    
    def compute_model_distance(
        self,
        model1: nn.Module,
        model2: nn.Module
    ) -> float:
        dict1 = model1.state_dict()
        dict2 = model2.state_dict()
        
        total_distance = 0.0
        for key in dict1.keys():
            diff = dict1[key] - dict2[key]
            total_distance += torch.norm(diff).item()
        
        return total_distance
    
    def reset_optimizer_states(self):
        if hasattr(self, '_adam_m'):
            del self._adam_m
            del self._adam_v
            del self._adam_t
        if hasattr(self, '_adagrad_g'):
            del self._adagrad_g
