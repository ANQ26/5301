from .federated_learning import FederatedAggregator, FederatedServer, FederatedClient, CommunicationManager
from .feature_extraction import TrajectoryExtractor, DataPreprocessor, DataAugmentation
from .models import LightweightCNN, LSTMModel, HybridModel, ModelPruner, ModelQuantizer
from .transfer_learning import TransferLearningManager, FewShotLearner, DomainAdapter
from .verification import HandwritingVerifier, StyleTransfer, RealTimeProcessor
from .edge_deployment import RaspberryOptimizer, ModelConverter, PerformanceBenchmark
from .utils import setup_logger, Config, save_checkpoint, load_checkpoint, calculate_metrics

__version__ = '1.0.0'
__author__ = 'Handwriting Recognition Team'

__all__ = [
    'FederatedAggregator', 'FederatedServer', 'FederatedClient', 'CommunicationManager',
    'TrajectoryExtractor', 'DataPreprocessor', 'DataAugmentation',
    'LightweightCNN', 'LSTMModel', 'HybridModel', 'ModelPruner', 'ModelQuantizer',
    'TransferLearningManager', 'FewShotLearner', 'DomainAdapter',
    'HandwritingVerifier', 'StyleTransfer', 'RealTimeProcessor',
    'RaspberryOptimizer', 'ModelConverter', 'PerformanceBenchmark',
    'setup_logger', 'Config', 'save_checkpoint', 'load_checkpoint', 'calculate_metrics'
]
