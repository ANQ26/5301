"""
联邦学习示例脚本
演示如何使用联邦学习框架进行去中心化模型训练
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.logger import get_logger
from models.lightweight_cnn import LightweightCNN, CNNConfig
from models.hybrid_model import HybridModel, HybridConfig
from federated_learning.server import FederatedServer, ServerConfig
from federated_learning.client import FederatedClient, ClientConfig
from federated_learning.aggregator import FederatedAggregator, AggregatorConfig


logger = get_logger(__name__)


class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples: int = 500, num_classes: int = 10):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self._generate_data()
    
    def _generate_data(self):
        self.images = torch.randn(self.num_samples, 1, 128, 128)
        self.trajectories = torch.randn(self.num_samples, 100, 7)
        self.labels = torch.randint(0, self.num_classes, (self.num_samples,))
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.images[idx], self.trajectories[idx], self.labels[idx]


def create_client_dataloaders(
    num_clients: int = 5,
    samples_per_client: int = 200,
    batch_size: int = 32
) -> List[torch.utils.data.DataLoader]:
    dataloaders = []
    
    for i in range(num_clients):
        dataset = DummyDataset(num_samples=samples_per_client)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )
        dataloaders.append(loader)
        logger.info(f"Client {i}: {samples_per_client} samples")
    
    return dataloaders


def demo_fedavg():
    logger.info("=" * 60)
    logger.info("FedAvg 联邦学习示例")
    logger.info("=" * 60)
    
    config = Config()
    num_clients = config.get('federated.num_clients', 5)
    num_rounds = config.get('federated.num_rounds', 5)
    
    hybrid_config = HybridConfig(
        cnn_input_channels=1,
        cnn_input_size=(128, 128),
        lstm_input_size=7,
        lstm_hidden_size=64,
        lstm_num_layers=2,
        num_classes=10,
        dropout=0.2,
        use_attention=True,
        fusion_method='concat'
    )
    global_model = HybridModel(hybrid_config)
    
    agg_config = AggregatorConfig(aggregation_method='fedavg')
    aggregator = FederatedAggregator(agg_config)
    
    server_config = ServerConfig(
        num_clients=num_clients,
        num_rounds=num_rounds,
        local_epochs=2,
        client_selection_rate=1.0
    )
    server = FederatedServer(global_model, aggregator, server_config)
    
    client_dataloaders = create_client_dataloaders(
        num_clients=num_clients,
        samples_per_client=200,
        batch_size=32
    )
    
    for i, dataloader in enumerate(client_dataloaders):
        client_config = ClientConfig(
            client_id=f'client_{i}',
            local_epochs=2,
            batch_size=32,
            learning_rate=0.001
        )
        
        client_model = HybridModel(hybrid_config)
        client_model.load_state_dict(global_model.state_dict())
        
        client = FederatedClient(
            model=client_model,
            train_loader=dataloader,
            config=client_config
        )
        
        server.register_client(client.client_id, client)
        logger.info(f"Registered client_{i}")
    
    logger.info(f"\n开始联邦训练，共 {num_rounds} 轮...")
    history = server.train(num_rounds=num_rounds)
    
    logger.info("\n训练历史:")
    for i, (loss, acc) in enumerate(zip(history.get('round_loss', []), history.get('round_accuracy', []))):
        logger.info(f"  Round {i+1}: Loss={loss:.4f}, Acc={acc:.4f}")
    
    torch.save({
        'model_state_dict': server.global_model.state_dict(),
        'history': history,
        'config': config.to_dict()
    }, './federated_model.pt')
    logger.info("\n模型已保存: ./federated_model.pt")
    
    return server, history


def demo_fedprox():
    logger.info("\n" + "=" * 60)
    logger.info("FedProx 联邦学习示例 (带近端正则化)")
    logger.info("=" * 60)
    
    config = Config()
    num_clients = 3
    num_rounds = 3
    
    cnn_config = CNNConfig(
        input_channels=1,
        input_height=128,
        input_width=128,
        num_classes=10,
        dropout=0.2
    )
    global_model = LightweightCNN(cnn_config)
    
    agg_config = AggregatorConfig(
        aggregation_method='fedprox',
        proximal_mu=0.1
    )
    aggregator = FederatedAggregator(agg_config)
    
    server_config = ServerConfig(
        num_clients=num_clients,
        num_rounds=num_rounds,
        local_epochs=2,
        client_selection_rate=1.0
    )
    server = FederatedServer(global_model, aggregator, server_config)
    
    client_dataloaders = create_client_dataloaders(
        num_clients=num_clients,
        samples_per_client=150,
        batch_size=16
    )
    
    for i, dataloader in enumerate(client_dataloaders):
        client_config = ClientConfig(
            client_id=f'client_{i}',
            local_epochs=2,
            batch_size=16,
            learning_rate=0.001,
            use_proximal=True,
            proximal_mu=0.1
        )
        
        client_model = LightweightCNN(cnn_config)
        client_model.load_state_dict(global_model.state_dict())
        
        client = FederatedClient(
            model=client_model,
            train_loader=dataloader,
            config=client_config
        )
        
        server.register_client(client.client_id, client)
    
    logger.info(f"\n开始 FedProx 训练，共 {num_rounds} 轮...")
    history = server.train(num_rounds=num_rounds)
    
    logger.info("\n训练历史:")
    for i, (loss, acc) in enumerate(zip(history.get('round_loss', []), history.get('round_accuracy', []))):
        logger.info(f"  Round {i+1}: Loss={loss:.4f}, Acc={acc:.4f}")
    
    return server, history


def demo_aggregation_methods():
    logger.info("\n" + "=" * 60)
    logger.info("聚合算法对比示例")
    logger.info("=" * 60)
    
    methods = ['fedavg', 'fedprox', 'fedadam', 'feddyn']
    
    cnn_config = CNNConfig(
        input_channels=1,
        input_height=128,
        input_width=128,
        num_classes=10
    )
    
    results = {}
    
    for method in methods:
        logger.info(f"\n测试聚合方法: {method}")
        
        global_model = LightweightCNN(cnn_config)
        
        agg_config = AggregatorConfig(
            aggregation_method=method,
            proximal_mu=0.1
        )
        aggregator = FederatedAggregator(agg_config)
        
        server_config = ServerConfig(
            num_clients=2,
            num_rounds=2,
            local_epochs=1
        )
        server = FederatedServer(global_model, aggregator, server_config)
        
        client_dataloaders = create_client_dataloaders(
            num_clients=2,
            samples_per_client=100,
            batch_size=32
        )
        
        for i, dataloader in enumerate(client_dataloaders):
            client_config = ClientConfig(
                client_id=f'client_{i}',
                local_epochs=1,
                batch_size=32,
                learning_rate=0.001
            )
            
            client_model = LightweightCNN(cnn_config)
            client_model.load_state_dict(global_model.state_dict())
            
            client = FederatedClient(client_model, dataloader, client_config)
            server.register_client(client.client_id, client)
        
        history = server.train(num_rounds=2)
        results[method] = history
        
        final_loss = history.get('round_loss', [0])[-1] if history.get('round_loss') else 0
        logger.info(f"  {method}: 最终损失 = {final_loss:.4f}")
    
    logger.info("\n聚合方法对比结果:")
    for method, history in results.items():
        losses = history.get('round_loss', [])
        accs = history.get('round_accuracy', [])
        if losses:
            logger.info(f"  {method}: 平均损失={np.mean(losses):.4f}, 平均准确率={np.mean(accs) if accs else 0:.4f}")
    
    return results


def main():
    logger.info("\n" + "=" * 60)
    logger.info("联邦学习框架演示")
    logger.info("=" * 60)
    
    demo_fedavg()
    
    demo_fedprox()
    
    demo_aggregation_methods()
    
    logger.info("\n" + "=" * 60)
    logger.info("演示完成！")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
