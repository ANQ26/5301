import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing import Dict, Any, Optional, List, Tuple
import copy
import random
from abc import ABC, abstractmethod

from .aggregator import FederatedAggregator
from .client import FederatedClient
from ..utils.logger import get_logger
from ..utils.metrics import MetricTracker


class FederatedServer:
    def __init__(
        self,
        model: nn.Module,
        test_dataset: Optional[Dataset] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str = 'cpu'
    ):
        self.device = device
        self.config = config or {}
        self.logger = get_logger("FederatedServer")
        
        self.global_model = copy.deepcopy(model).to(self.device)
        self.test_dataset = test_dataset
        
        self.clients: Dict[int, FederatedClient] = {}
        
        self.aggregator = FederatedAggregator(
            method=self.config.get('aggregation_method', 'fedavg'),
            secure_aggregation=self.config.get('secure_aggregation', True),
            privacy_config=self.config.get('privacy', {})
        )
        
        self.round_counter = 0
        self.best_accuracy = 0.0
        self.best_model = None
        
        self.train_history: List[Dict[str, Any]] = []
        self.test_history: List[Dict[str, Any]] = []
    
    def register_client(self, client: FederatedClient):
        self.clients[client.client_id] = client
        self.logger.info(f"Client {client.client_id} registered successfully")
    
    def unregister_client(self, client_id: int):
        if client_id in self.clients:
            del self.clients[client_id]
            self.logger.info(f"Client {client_id} unregistered")
    
    def get_registered_clients(self) -> List[FederatedClient]:
        return list(self.clients.values())
    
    def select_clients(self, selection_rate: Optional[float] = None) -> List[FederatedClient]:
        rate = selection_rate or self.config.get('client_selection_rate', 1.0)
        
        all_clients = self.get_registered_clients()
        
        if rate >= 1.0:
            return all_clients
        
        num_selected = max(1, int(len(all_clients) * rate))
        selected_clients = random.sample(all_clients, num_selected)
        
        self.logger.info(f"Selected {num_selected} out of {len(all_clients)} clients for this round")
        
        return selected_clients
    
    def broadcast_global_model(self, clients: Optional[List[FederatedClient]] = None):
        target_clients = clients or self.get_registered_clients()
        
        for client in target_clients:
            client.receive_global_model(self.global_model)
        
        self.logger.info(f"Broadcast global model to {len(target_clients)} clients")
    
    def train_round(
        self,
        local_epochs: Optional[int] = None,
        client_selection_rate: Optional[float] = None
    ) -> Dict[str, Any]:
        self.round_counter += 1
        
        selected_clients = self.select_clients(client_selection_rate)
        
        if not selected_clients:
            self.logger.warning("No clients selected for training")
            return {}
        
        self.broadcast_global_model(selected_clients)
        
        client_results = []
        client_models = []
        client_weights = []
        
        for client in selected_clients:
            result = client.train(local_epochs)
            client_results.append(result)
            client_models.append(client.get_local_model())
            client_weights.append(client.get_data_size())
        
        total_samples = sum(client_weights)
        normalized_weights = [w / total_samples for w in client_weights]
        
        self.global_model = self.aggregator.aggregate(
            self.global_model,
            client_models,
            normalized_weights
        )
        
        round_metrics = self._aggregate_client_metrics(client_results)
        self.train_history.append(round_metrics)
        
        test_metrics = self.test_global_model()
        if test_metrics:
            self.test_history.append(test_metrics)
            
            accuracy = test_metrics.get('accuracy', 0.0)
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.best_model = copy.deepcopy(self.global_model)
        
        self.logger.info(
            f"Round {self.round_counter} - "
            f"Avg Train Accuracy: {round_metrics.get('accuracy', 0):.4f}, "
            f"Test Accuracy: {test_metrics.get('accuracy', 0) if test_metrics else 'N/A'}"
        )
        
        return {
            'round': self.round_counter,
            'num_clients': len(selected_clients),
            'train_metrics': round_metrics,
            'test_metrics': test_metrics,
            'client_results': client_results
        }
    
    def _aggregate_client_metrics(
        self,
        client_results: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        if not client_results:
            return {}
        
        aggregated = {}
        total_samples = sum(r['num_samples'] for r in client_results)
        
        all_metric_keys = set()
        for result in client_results:
            all_metric_keys.update(result['train_metrics'].keys())
        
        for metric_key in all_metric_keys:
            weighted_sum = 0.0
            for result in client_results:
                if metric_key in result['train_metrics']:
                    weighted_sum += result['train_metrics'][metric_key] * result['num_samples']
            
            aggregated[metric_key] = weighted_sum / total_samples if total_samples > 0 else 0.0
        
        return aggregated
    
    def test_global_model(self) -> Dict[str, float]:
        if self.test_dataset is None:
            return {}
        
        from torch.utils.data import DataLoader
        from ..utils.metrics import calculate_metrics
        
        batch_size = self.config.get('batch_size', 32)
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        self.global_model.eval()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        batch_count = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data = data.to(self.device)
                target = target.to(self.device)
                
                output = self.global_model(data)
                
                if isinstance(output, dict):
                    output = output.get('logits', output)
                
                loss = criterion(output, target)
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
        
        return metrics
    
    def get_global_model(self) -> nn.Module:
        return self.global_model
    
    def get_best_model(self) -> Optional[nn.Module]:
        return self.best_model
    
    def run_federated_training(
        self,
        num_rounds: Optional[int] = None,
        local_epochs: Optional[int] = None,
        client_selection_rate: Optional[float] = None
    ) -> Dict[str, Any]:
        rounds = num_rounds or self.config.get('num_rounds', 10)
        
        self.logger.info(f"Starting federated training for {rounds} rounds")
        
        for round_idx in range(rounds):
            self.train_round(local_epochs, client_selection_rate)
        
        final_test_metrics = self.test_global_model()
        
        self.logger.info(
            f"Federated training completed. "
            f"Best accuracy: {self.best_accuracy:.4f}, "
            f"Final accuracy: {final_test_metrics.get('accuracy', 0):.4f}"
        )
        
        return {
            'num_rounds': rounds,
            'best_accuracy': self.best_accuracy,
            'final_metrics': final_test_metrics,
            'train_history': self.train_history,
            'test_history': self.test_history
        }
    
    def save_checkpoint(self, path: str):
        from ..utils.data_utils import save_checkpoint
        
        save_checkpoint(
            model=self.global_model,
            optimizer=None,
            epoch=self.round_counter,
            loss=self.test_history[-1].get('loss', float('inf')) if self.test_history else float('inf'),
            save_path=path,
            additional_info={
                'best_accuracy': self.best_accuracy,
                'train_history': self.train_history,
                'test_history': self.test_history
            }
        )
        self.logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        from ..utils.data_utils import load_checkpoint
        
        self.global_model, info = load_checkpoint(self.global_model, path, device=self.device)
        self.round_counter = info['epoch']
        
        self.logger.info(f"Checkpoint loaded from {path}, starting from round {self.round_counter}")
        
        return info
