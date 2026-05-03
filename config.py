import os
import json
from typing import Any, Dict, Optional


class Config:
    _instance = None
    _config = {}
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_default_config()
        return cls._instance
    
    def _load_default_config(self):
        self._config = {
            'federated': {
                'num_clients': 5,
                'num_rounds': 10,
                'local_epochs': 2,
                'batch_size': 32,
                'learning_rate': 0.001,
                'aggregation_method': 'fedavg',
                'client_selection_rate': 1.0,
                'secure_aggregation': True,
                'communication_timeout': 300,
            },
            
            'model': {
                'input_size': (128, 128),
                'num_classes': 10,
                'model_type': 'hybrid',
                'hidden_size': 64,
                'num_layers': 2,
                'dropout': 0.2,
                'weight_decay': 0.0001,
            },
            
            'feature_extraction': {
                'use_opencv': True,
                'trajectory_length': 100,
                'feature_dim': 256,
                'normalize': True,
                'augmentation': True,
                'noise_std': 0.1,
            },
            
            'transfer_learning': {
                'pretrained': True,
                'freeze_layers': 3,
                'fine_tune_epochs': 5,
                'few_shot_k': 5,
                'use_domain_adaptation': True,
                'lambda_adapt': 0.5,
            },
            
            'verification': {
                'threshold': 0.85,
                'use_siamese': True,
                'style_transfer_strength': 0.7,
                'realtime_fps': 30,
            },
            
            'edge_deployment': {
                'target_device': 'raspberry_pi_4',
                'quantization': True,
                'pruning': True,
                'pruning_ratio': 0.5,
                'use_tflite': True,
                'use_ncnn': False,
            },
            
            'training': {
                'epochs': 20,
                'batch_size': 32,
                'learning_rate': 0.001,
                'momentum': 0.9,
                'scheduler': 'cosine',
                'warmup_epochs': 3,
                'gradient_clip': 1.0,
                'early_stopping_patience': 5,
            },
            
            'data': {
                'train_ratio': 0.8,
                'val_ratio': 0.1,
                'test_ratio': 0.1,
                'data_dir': './data',
                'cache_dir': './cache',
                'num_workers': 4,
                'pin_memory': True,
            },
            
            'logging': {
                'level': 'INFO',
                'log_dir': './logs',
                'save_checkpoints': True,
                'checkpoint_interval': 5,
                'use_tensorboard': True,
            },
            
            'privacy': {
                'use_dp': True,
                'dp_epsilon': 1.0,
                'dp_delta': 1e-5,
                'dp_clip_norm': 1.0,
                'add_noise': True,
                'noise_multiplier': 0.1,
            }
        }
    
    def load_from_file(self, config_path: str):
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                loaded_config = json.load(f)
                self._config = self._deep_update(self._config, loaded_config)
    
    def save_to_file(self, config_path: str):
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self._config, f, indent=2, ensure_ascii=False)
    
    def get(self, key: str, default: Optional[Any] = None) -> Any:
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set(self, key: str, value: Any):
        keys = key.split('.')
        config = self._config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
    
    def _deep_update(self, original: Dict, update: Dict) -> Dict:
        for key, value in update.items():
            if key in original and isinstance(original[key], dict) and isinstance(value, dict):
                original[key] = self._deep_update(original[key], value)
            else:
                original[key] = value
        return original
    
    def to_dict(self) -> Dict:
        return self._config.copy()
    
    def __repr__(self) -> str:
        return f"Config({json.dumps(self._config, indent=2, ensure_ascii=False)})"
