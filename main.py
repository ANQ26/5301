"""
基于联邦学习的边缘端个性化手写笔迹识别系统
主程序入口
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils.logger import get_logger


logger = get_logger(__name__)


class HandwritingSystem:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        logger.info(f"Using device: {self.device}")
        
        self._models: Dict[str, Any] = {}
        self._modules: Dict[str, Any] = {}
        
        self._initialize_modules()
    
    def _initialize_modules(self):
        logger.info("Initializing system modules...")
        
        try:
            from models.lightweight_cnn import LightweightCNN, CNNConfig
            cnn_config = CNNConfig(
                input_channels=1,
                input_height=128,
                input_width=128,
                num_classes=self.config.get('model.num_classes', 10),
                dropout=self.config.get('model.dropout', 0.2)
            )
            self._models['cnn'] = LightweightCNN(cnn_config).to(self.device)
            logger.info("Lightweight CNN model initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize CNN model: {e}")
        
        try:
            from models.lstm_model import LSTMModel, LSTMConfig
            lstm_config = LSTMConfig(
                input_size=7,
                hidden_size=self.config.get('model.hidden_size', 64),
                num_layers=self.config.get('model.num_layers', 2),
                num_classes=self.config.get('model.num_classes', 10),
                dropout=self.config.get('model.dropout', 0.2),
                bidirectional=False,
                use_attention=True
            )
            self._models['lstm'] = LSTMModel(lstm_config).to(self.device)
            logger.info("LSTM model initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize LSTM model: {e}")
        
        try:
            from models.hybrid_model import HybridModel, HybridConfig
            hybrid_config = HybridConfig(
                cnn_input_channels=1,
                cnn_input_size=(128, 128),
                lstm_input_size=7,
                lstm_hidden_size=self.config.get('model.hidden_size', 64),
                lstm_num_layers=self.config.get('model.num_layers', 2),
                num_classes=self.config.get('model.num_classes', 10),
                dropout=self.config.get('model.dropout', 0.2),
                bidirectional=False,
                use_attention=True,
                fusion_method='concat'
            )
            self._models['hybrid'] = HybridModel(hybrid_config).to(self.device)
            logger.info("Hybrid model initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize Hybrid model: {e}")
        
        try:
            from verification.handwriting_verifier import HandwritingVerifier, VerificationConfig
            verifier_config = VerificationConfig(
                embedding_dim=128,
                threshold=self.config.get('verification.threshold', 0.85),
                use_dynamic_threshold=True,
                similarity_method='cosine'
            )
            self._modules['verifier'] = HandwritingVerifier(verifier_config)
            logger.info("Handwriting verifier initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize verifier: {e}")
        
        try:
            from verification.style_transfer import StyleTransfer, StyleTransferConfig
            style_config = StyleTransferConfig(
                content_weight=1.0,
                style_weight=100000.0,
                style_transfer_strength=self.config.get('verification.style_transfer_strength', 0.7)
            )
            self._modules['style_transfer'] = StyleTransfer(style_config)
            logger.info("Style transfer initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize style transfer: {e}")
        
        try:
            from verification.realtime_processor import RealTimeProcessor, RealTimeConfig
            rt_config = RealTimeConfig(
                fps=self.config.get('verification.realtime_fps', 30),
                frame_width=640,
                frame_height=480
            )
            self._modules['realtime'] = RealTimeProcessor(
                rt_config,
                verifier=self._modules.get('verifier'),
                style_transfer=self._modules.get('style_transfer')
            )
            logger.info("Real-time processor initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize real-time processor: {e}")
        
        try:
            from federated_learning.server import FederatedServer, ServerConfig
            from federated_learning.aggregator import FederatedAggregator, AggregatorConfig
            
            agg_config = AggregatorConfig(
                aggregation_method=self.config.get('federated.aggregation_method', 'fedavg')
            )
            aggregator = FederatedAggregator(agg_config)
            
            server_config = ServerConfig(
                num_clients=self.config.get('federated.num_clients', 5),
                num_rounds=self.config.get('federated.num_rounds', 10),
                local_epochs=self.config.get('federated.local_epochs', 2),
                client_selection_rate=self.config.get('federated.client_selection_rate', 1.0)
            )
            self._modules['federated_server'] = FederatedServer(
                model=self._models.get('hybrid', self._models.get('cnn')),
                aggregator=aggregator,
                config=server_config
            )
            logger.info("Federated server initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize federated server: {e}")
        
        logger.info("System initialization complete")
    
    def get_model(self, model_type: str = 'hybrid') -> Optional[nn.Module]:
        return self._models.get(model_type)
    
    def get_module(self, module_name: str) -> Optional[Any]:
        return self._modules.get(module_name)
    
    def train_model(
        self,
        train_loader: torch.utils.data.DataLoader,
        model_type: str = 'hybrid',
        num_epochs: int = None,
        learning_rate: float = None,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, List[float]]:
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return {}
        
        num_epochs = num_epochs or self.config.get('training.epochs', 20)
        learning_rate = learning_rate or self.config.get('training.learning_rate', 0.001)
        
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=self.config.get('training.weight_decay', 0.0001)
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs
        )
        
        criterion = nn.CrossEntropyLoss()
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        model = model.to(self.device)
        
        for epoch in range(num_epochs):
            model.train()
            train_losses = []
            correct = 0
            total = 0
            
            for batch in train_loader:
                if len(batch) == 3:
                    images, trajectories, labels = batch
                    images = images.to(self.device)
                    trajectories = trajectories.to(self.device)
                    labels = labels.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    if model_type == 'hybrid' and hasattr(model, 'forward'):
                        try:
                            outputs = model(image_input=images, trajectory_input=trajectories)
                        except TypeError:
                            outputs = model(images)
                    else:
                        outputs = model(images)
                elif len(batch) == 2:
                    data, labels = batch
                    data = data.to(self.device)
                    labels = labels.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(data)
                else:
                    continue
                
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs)
                else:
                    logits = outputs
                
                loss = criterion(logits, labels)
                loss.backward()
                
                gradient_clip = self.config.get('training.gradient_clip', 1.0)
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                
                optimizer.step()
                
                train_losses.append(loss.item())
                
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            scheduler.step()
            
            avg_train_loss = np.mean(train_losses)
            train_acc = correct / total if total > 0 else 0.0
            
            history['train_loss'].append(avg_train_loss)
            history['train_acc'].append(train_acc)
            
            val_loss = None
            val_acc = None
            
            if val_loader is not None:
                val_loss, val_acc = self._validate(model, val_loader, criterion)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
            
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}"
                + (f", Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}" if val_loss is not None else "")
            )
        
        return history
    
    def _validate(
        self,
        model: nn.Module,
        val_loader: torch.utils.data.DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        model.eval()
        val_losses = []
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    images, trajectories, labels = batch
                    images = images.to(self.device)
                    trajectories = trajectories.to(self.device)
                    labels = labels.to(self.device)
                    
                    try:
                        outputs = model(image_input=images, trajectory_input=trajectories)
                    except TypeError:
                        outputs = model(images)
                elif len(batch) == 2:
                    data, labels = batch
                    data = data.to(self.device)
                    labels = labels.to(self.device)
                    outputs = model(data)
                else:
                    continue
                
                if isinstance(outputs, dict):
                    logits = outputs.get('logits', outputs)
                else:
                    logits = outputs
                
                loss = criterion(logits, labels)
                val_losses.append(loss.item())
                
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = np.mean(val_losses) if val_losses else 0.0
        acc = correct / total if total > 0 else 0.0
        
        return avg_loss, acc
    
    def predict(
        self,
        image: Optional[torch.Tensor] = None,
        trajectory: Optional[torch.Tensor] = None,
        model_type: str = 'hybrid',
        return_probs: bool = False
    ) -> Tuple[int, Optional[np.ndarray]]:
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return -1, None
        
        model.eval()
        
        with torch.no_grad():
            if image is not None:
                if image.dim() == 3:
                    image = image.unsqueeze(0)
                image = image.to(self.device)
            
            if trajectory is not None:
                if trajectory.dim() == 2:
                    trajectory = trajectory.unsqueeze(0)
                trajectory = trajectory.to(self.device)
            
            if image is not None and trajectory is not None:
                try:
                    outputs = model(image_input=image, trajectory_input=trajectories)
                except TypeError:
                    outputs = model(image)
            elif image is not None:
                outputs = model(image)
            elif trajectory is not None:
                outputs = model(trajectory)
            else:
                logger.error("Must provide either image or trajectory")
                return -1, None
            
            if isinstance(outputs, dict):
                logits = outputs.get('logits', outputs)
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probs, dim=1).item()
            
            if return_probs:
                return predicted_class, probs.cpu().numpy()[0]
            else:
                return predicted_class, None
    
    def save_model(self, filepath: str, model_type: str = 'hybrid'):
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return
        
        import os
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': self.config.to_dict(),
            'model_type': model_type
        }, filepath)
        
        logger.info(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str, model_type: Optional[str] = None):
        checkpoint = torch.load(filepath, map_location=self.device)
        
        if model_type is None:
            model_type = checkpoint.get('model_type', 'hybrid')
        
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        logger.info(f"Model loaded from: {filepath}")
    
    def run_federated_training(
        self,
        client_dataloaders: List[torch.utils.data.DataLoader],
        num_rounds: Optional[int] = None
    ) -> Dict[str, Any]:
        server = self.get_module('federated_server')
        if server is None:
            logger.error("Federated server not initialized")
            return {}
        
        num_rounds = num_rounds or self.config.get('federated.num_rounds', 10)
        
        try:
            from federated_learning.client import FederatedClient, ClientConfig
            
            clients = []
            for i, dataloader in enumerate(client_dataloaders):
                client_config = ClientConfig(
                    client_id=f'client_{i}',
                    local_epochs=self.config.get('federated.local_epochs', 2),
                    batch_size=self.config.get('federated.batch_size', 32),
                    learning_rate=self.config.get('federated.learning_rate', 0.001)
                )
                
                client_model = type(server.global_model)()
                client_model.load_state_dict(server.global_model.state_dict())
                
                client = FederatedClient(
                    model=client_model,
                    train_loader=dataloader,
                    config=client_config
                )
                clients.append(client)
            
            for client in clients:
                server.register_client(client.client_id, client)
            
            history = server.train(num_rounds=num_rounds)
            
            return history
        
        except Exception as e:
            logger.error(f"Federated training failed: {e}")
            return {}
    
    def optimize_for_edge(
        self,
        model_type: str = 'hybrid',
        target_device: str = 'raspberry_pi_4',
        output_dir: str = './deploy'
    ) -> Dict[str, str]:
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return {}
        
        try:
            from edge_deployment.raspberry_optimizer import RaspberryOptimizer, RaspberryConfig
            
            opt_config = RaspberryConfig(
                target_device=target_device,
                enable_quantization=True,
                enable_pruning=True,
                pruning_ratio=0.5
            )
            
            optimizer = RaspberryOptimizer(opt_config)
            
            package_files = optimizer.create_deployment_package(
                model=model,
                output_dir=output_dir,
                model_name=f'handwriting_{model_type}'
            )
            
            script_path = os.path.join(output_dir, 'deploy_inference.py')
            optimizer.generate_deployment_script(
                output_path=script_path,
                model_path=package_files.get('torchscript', f'./{model_type}.pt'),
                model_type='torchscript'
            )
            package_files['deployment_script'] = script_path
            
            logger.info(f"Edge optimization complete. Files: {package_files}")
            
            return package_files
        
        except Exception as e:
            logger.error(f"Edge optimization failed: {e}")
            return {}
    
    def benchmark(
        self,
        model_type: str = 'hybrid',
        input_tensor: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        model = self.get_model(model_type)
        if model is None:
            logger.error(f"Model '{model_type}' not found")
            return {}
        
        try:
            from edge_deployment.performance_benchmark import PerformanceBenchmark, BenchmarkConfig
            
            bench_config = BenchmarkConfig(
                warmup_iterations=10,
                test_iterations=100,
                input_size=(1, 128, 128)
            )
            
            benchmark = PerformanceBenchmark(bench_config)
            
            if input_tensor is None:
                input_tensor = torch.randn(1, 1, 128, 128)
            
            results = benchmark.run_full_benchmark(
                model=model,
                image_input=input_tensor,
                device=str(self.device)
            )
            
            benchmark.print_report(results)
            
            return results
        
        except Exception as e:
            logger.error(f"Benchmark failed: {e}")
            return {}
    
    def register_user(
        self,
        user_id: str,
        images: Optional[List[torch.Tensor]] = None,
        trajectories: Optional[List[torch.Tensor]] = None
    ) -> bool:
        verifier = self.get_module('verifier')
        if verifier is None:
            logger.error("Verifier not initialized")
            return False
        
        return verifier.register_user(user_id, images, trajectories)
    
    def verify_user(
        self,
        user_id: str,
        image: Optional[torch.Tensor] = None,
        trajectory: Optional[torch.Tensor] = None
    ) -> Optional[Any]:
        verifier = self.get_module('verifier')
        if verifier is None:
            logger.error("Verifier not initialized")
            return None
        
        return verifier.verify(user_id, image, trajectory, return_details=True)
    
    def apply_style_transfer(
        self,
        content_image: torch.Tensor,
        style_id: Optional[str] = None,
        style_image: Optional[torch.Tensor] = None,
        alpha: float = 0.7
    ) -> Optional[torch.Tensor]:
        style_transfer = self.get_module('style_transfer')
        if style_transfer is None:
            logger.error("Style transfer not initialized")
            return None
        
        return style_transfer.transfer_style(
            content_image, style_id, style_image, alpha)


def main():
    parser = argparse.ArgumentParser(
        description='基于联邦学习的边缘端个性化手写笔迹识别系统'
    )
    
    parser.add_argument(
        '--config', type=str, default=None,
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--mode', type=str, default='demo',
        choices=['train', 'predict', 'federated', 'deploy', 'benchmark', 'demo'],
        help='运行模式'
    )
    
    parser.add_argument(
        '--model', type=str, default='hybrid',
        choices=['cnn', 'lstm', 'hybrid'],
        help='模型类型'
    )
    
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='训练轮数'
    )
    
    parser.add_argument(
        '--lr', type=float, default=None,
        help='学习率'
    )
    
    parser.add_argument(
        '--save_path', type=str, default='./models/model.pt',
        help='模型保存路径'
    )
    
    parser.add_argument(
        '--load_path', type=str, default=None,
        help='模型加载路径'
    )
    
    parser.add_argument(
        '--deploy_dir', type=str, default='./deploy',
        help='部署文件输出目录'
    )
    
    parser.add_argument(
        '--target_device', type=str, default='raspberry_pi_4',
        choices=['raspberry_pi_zero', 'raspberry_pi_3', 'raspberry_pi_4', 'raspberry_pi_5'],
        help='目标边缘设备'
    )
    
    args = parser.parse_args()
    
    config = Config()
    if args.config:
        config.load_from_file(args.config)
    
    system = HandwritingSystem(config)
    
    if args.load_path and os.path.exists(args.load_path):
        system.load_model(args.load_path, args.model)
    
    if args.mode == 'train':
        logger.info("=== 训练模式 ===")
        
        dummy_dataset = create_dummy_dataset()
        train_loader = torch.utils.data.DataLoader(
            dummy_dataset,
            batch_size=config.get('training.batch_size', 32),
            shuffle=True
        )
        
        history = system.train_model(
            train_loader=train_loader,
            model_type=args.model,
            num_epochs=args.epochs,
            learning_rate=args.lr
        )
        
        system.save_model(args.save_path, args.model)
        
        logger.info(f"训练完成。损失: {history['train_loss'][-1]:.4f}")
    
    elif args.mode == 'predict':
        logger.info("=== 预测模式 ===")
        
        dummy_image = torch.randn(1, 128, 128)
        
        predicted_class, probs = system.predict(
            image=dummy_image,
            model_type=args.model,
            return_probs=True
        )
        
        logger.info(f"预测类别: {predicted_class}")
        if probs is not None:
            logger.info(f"类别概率: {probs}")
    
    elif args.mode == 'federated':
        logger.info("=== 联邦学习模式 ===")
        
        num_clients = config.get('federated.num_clients', 5)
        client_dataloaders = []
        
        for i in range(num_clients):
            dummy_dataset = create_dummy_dataset(num_samples=200)
            loader = torch.utils.data.DataLoader(
                dummy_dataset,
                batch_size=config.get('federated.batch_size', 32),
                shuffle=True
            )
            client_dataloaders.append(loader)
        
        history = system.run_federated_training(client_dataloaders)
        
        logger.info(f"联邦学习完成。轮数: {len(history.get('round_loss', []))}")
        
        system.save_model(args.save_path, args.model)
    
    elif args.mode == 'deploy':
        logger.info("=== 部署模式 ===")
        
        package_files = system.optimize_for_edge(
            model_type=args.model,
            target_device=args.target_device,
            output_dir=args.deploy_dir
        )
        
        logger.info(f"部署包已创建:")
        for name, path in package_files.items():
            logger.info(f"  {name}: {path}")
    
    elif args.mode == 'benchmark':
        logger.info("=== 基准测试模式 ===")
        
        dummy_input = torch.randn(1, 1, 128, 128)
        
        results = system.benchmark(
            model_type=args.model,
            input_tensor=dummy_input
        )
        
        results_path = os.path.join(args.deploy_dir, 'benchmark_results.json')
        try:
            import json
            os.makedirs(args.deploy_dir, exist_ok=True)
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"基准测试结果已保存: {results_path}")
        except Exception as e:
            logger.warning(f"保存基准测试结果失败: {e}")
    
    elif args.mode == 'demo':
        logger.info("=== 演示模式 ===")
        logger.info("系统已初始化完成！")
        logger.info("")
        logger.info("可用功能:")
        logger.info("  1. 模型训练 (--mode train")
        logger.info("  2. 联邦学习 (--mode federated)")
        logger.info("  3. 边缘部署优化 (--mode deploy)")
        logger.info("  4. 性能基准测试 (--mode benchmark)")
        logger.info("  5. 笔迹验证 (verification模块)")
        logger.info("  6. 风格迁移 (style_transfer模块)")
        logger.info("  7. 实时处理 (realtime模块)")
        logger.info("")
        logger.info("示例命令:")
        logger.info("  python main.py --mode train --epochs 10 --model hybrid")
        logger.info("  python main.py --mode deploy --target_device raspberry_pi_4")
        logger.info("  python main.py --mode benchmark")
        logger.info("")
        
        print("\n" + "=" * 60)
        print("基于联邦学习的边缘端个性化手写笔迹识别系统")
        print("=" * 60)
        print("\n系统模块状态:")
        
        for name, model in system._models.items():
            if model is not None:
                print(f"  ✓ {name.upper()} 模型已加载")
        
        for name, module in system._modules.items():
            if module is not None:
                print(f"  ✓ {name} 模块已初始化")
        
        print("\n" + "=" * 60)


def create_dummy_dataset(num_samples: int = 1000, num_classes: int = 10):
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples: int, num_classes: int):
            self.num_samples = num_samples
            self.num_classes = num_classes
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            image = torch.randn(1, 128, 128)
            trajectory = torch.randn(100, 7)
            label = torch.tensor(np.random.randint(0, self.num_classes))
            return image, trajectory, label
    
    return DummyDataset(num_samples, num_classes)


if __name__ == '__main__':
    main()
