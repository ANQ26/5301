import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass

from .lightweight_cnn import LightweightCNN, CNNConfig
from .lstm_model import LSTMModel, LSTMConfig, AttentionLayer


@dataclass
class HybridConfig:
    cnn_input_channels: int = 1
    cnn_input_size: Tuple[int, int] = (128, 128)
    lstm_input_size: int = 7
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    num_classes: int = 10
    dropout: float = 0.2
    bidirectional: bool = False
    use_attention: bool = True
    fusion_method: str = 'concat'


class HybridModel(nn.Module):
    def __init__(self, config: Optional[HybridConfig] = None):
        super().__init__()
        
        self.config = config or HybridConfig()
        
        cnn_config = CNNConfig(
            input_channels=self.config.cnn_input_channels,
            input_height=self.config.cnn_input_size[0],
            input_width=self.config.cnn_input_size[1],
            num_classes=self.config.num_classes,
            dropout=self.config.dropout
        )
        self.cnn = LightweightCNN(cnn_config)
        
        lstm_config = LSTMConfig(
            input_size=self.config.lstm_input_size,
            hidden_size=self.config.lstm_hidden_size,
            num_layers=self.config.lstm_num_layers,
            num_classes=self.config.num_classes,
            dropout=self.config.dropout,
            bidirectional=self.config.bidirectional,
            use_attention=self.config.use_attention
        )
        self.lstm = LSTMModel(lstm_config)
        
        self.cnn_feature_dim = self.cnn.feature_dim
        self.lstm_feature_dim = self.config.lstm_hidden_size * (2 if self.config.bidirectional else 1)
        
        if self.config.fusion_method == 'concat':
            fusion_dim = self.cnn_feature_dim + self.lstm_feature_dim
        elif self.config.fusion_method == 'add':
            fusion_dim = max(self.cnn_feature_dim, self.lstm_feature_dim)
            self.cnn_proj = nn.Linear(self.cnn_feature_dim, fusion_dim)
            self.lstm_proj = nn.Linear(self.lstm_feature_dim, fusion_dim)
        elif self.config.fusion_method == 'attention':
            fusion_dim = self.cnn_feature_dim + self.lstm_feature_dim
            self.fusion_attention = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim // 2),
                nn.Tanh(),
                nn.Linear(fusion_dim // 2, 2)
            )
        else:
            fusion_dim = self.cnn_feature_dim + self.lstm_feature_dim
        
        self.fusion_method = self.config.fusion_method
        
        self.dropout = nn.Dropout(self.config.dropout)
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(fusion_dim // 2, self.config.num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        if self.config.fusion_method == 'add':
            nn.init.kaiming_normal_(self.cnn_proj.weight, nonlinearity='relu')
            nn.init.zeros_(self.cnn_proj.bias)
            nn.init.kaiming_normal_(self.lstm_proj.weight, nonlinearity='relu')
            nn.init.zeros_(self.lstm_proj.bias)
        
        if self.config.fusion_method == 'attention':
            for m in self.fusion_attention.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='tanh')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
    
    def _fuse_features(
        self,
        cnn_features: torch.Tensor,
        lstm_features: torch.Tensor
    ) -> torch.Tensor:
        if self.fusion_method == 'concat':
            fused = torch.cat([cnn_features, lstm_features], dim=-1)
        elif self.fusion_method == 'add':
            cnn_proj = self.cnn_proj(cnn_features)
            lstm_proj = self.lstm_proj(lstm_features)
            fused = cnn_proj + lstm_proj
        elif self.fusion_method == 'attention':
            concat_features = torch.cat([cnn_features, lstm_features], dim=-1)
            attention_weights = F.softmax(self.fusion_attention(concat_features), dim=-1)
            
            cnn_weight = attention_weights[:, 0:1]
            lstm_weight = attention_weights[:, 1:2]
            
            fused = cnn_weight * cnn_features + lstm_weight * lstm_features
            fused = torch.cat([fused, concat_features], dim=-1)
        else:
            fused = torch.cat([cnn_features, lstm_features], dim=-1)
        
        return fused
    
    def forward(
        self,
        image_input: torch.Tensor,
        trajectory_input: torch.Tensor,
        return_features: bool = False
    ) -> torch.Tensor:
        cnn_output = self.cnn(image_input, return_features=True)
        cnn_features = cnn_output['features']
        
        lstm_output = self.lstm(trajectory_input, return_features=True)
        lstm_features = lstm_output['features']
        
        cnn_features = self.dropout(cnn_features)
        lstm_features = self.dropout(lstm_features)
        
        fused_features = self._fuse_features(cnn_features, lstm_features)
        fused_features = self.dropout(fused_features)
        
        logits = self.classifier(fused_features)
        
        if return_features:
            return {
                'logits': logits,
                'cnn_features': cnn_features,
                'lstm_features': lstm_features,
                'fused_features': fused_features
            }
        else:
            return logits
    
    def get_cnn_features(self, image_input: torch.Tensor) -> torch.Tensor:
        return self.cnn.get_features(image_input)
    
    def get_lstm_features(self, trajectory_input: torch.Tensor) -> torch.Tensor:
        return self.lstm.get_features(trajectory_input)


class TwoStreamCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.2,
        use_se: bool = True
    ):
        super().__init__()
        
        self.spatial_stream = self._build_cnn_stream(1, 64, use_se)
        self.temporal_stream = self._build_cnn_stream(3, 64, use_se)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        
        self._initialize_weights()
    
    def _build_cnn_stream(
        self,
        in_channels: int,
        out_channels: int,
        use_se: bool
    ) -> nn.Sequential:
        from .lightweight_cnn import DepthwiseSeparableConv, SEBlock
        
        layers = []
        
        layers.extend([
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        ])
        
        layers.append(DepthwiseSeparableConv(32, 64, stride=1))
        layers.append(DepthwiseSeparableConv(64, 128, stride=2))
        
        if use_se:
            layers.append(SEBlock(128))
        
        layers.append(DepthwiseSeparableConv(128, 128, stride=1))
        layers.append(DepthwiseSeparableConv(128, 256, stride=2))
        
        if use_se:
            layers.append(SEBlock(256))
        
        layers.extend([
            nn.Conv2d(256, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        ])
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def forward(
        self,
        spatial_input: torch.Tensor,
        temporal_input: torch.Tensor,
        return_features: bool = False
    ) -> torch.Tensor:
        spatial_features = self.spatial_stream(spatial_input)
        temporal_features = self.temporal_stream(temporal_input)
        
        concatenated = torch.cat([spatial_features, temporal_features], dim=1)
        
        fused = self.fusion_conv(concatenated)
        
        pooled = self.avgpool(fused)
        pooled = torch.flatten(pooled, 1)
        
        logits = self.classifier(pooled)
        
        if return_features:
            return {
                'logits': logits,
                'spatial_features': spatial_features,
                'temporal_features': temporal_features,
                'fused_features': pooled
            }
        else:
            return logits


class SiameseNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        num_classes: int = 10,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        self.encoder = self._build_encoder(embedding_dim, dropout)
        
        self.distance_layer = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes)
        )
        
        self._initialize_weights()
    
    def _build_encoder(self, embedding_dim: int, dropout: float) -> nn.Sequential:
        from .lightweight_cnn import DepthwiseSeparableConv, SEBlock
        
        layers = []
        
        layers.extend([
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        ])
        
        layers.append(DepthwiseSeparableConv(32, 64, stride=1))
        layers.append(DepthwiseSeparableConv(64, 128, stride=2))
        layers.append(SEBlock(128))
        
        layers.append(DepthwiseSeparableConv(128, 256, stride=2))
        layers.append(SEBlock(256))
        
        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
    
    def forward(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        return_embeddings: bool = False
    ) -> torch.Tensor:
        embed1 = self.forward_one(x1)
        
        if x2 is not None:
            embed2 = self.forward_one(x2)
            
            concatenated = torch.cat([embed1, embed2], dim=1)
            similarity = torch.sigmoid(self.distance_layer(concatenated))
            
            logits1 = self.classifier(embed1)
            logits2 = self.classifier(embed2)
            
            if return_embeddings:
                return {
                    'similarity': similarity,
                    'logits1': logits1,
                    'logits2': logits2,
                    'embed1': embed1,
                    'embed2': embed2
                }
            else:
                return {
                    'similarity': similarity,
                    'logits1': logits1,
                    'logits2': logits2
                }
        else:
            logits = self.classifier(embed1)
            
            if return_embeddings:
                return {
                    'logits': logits,
                    'embeddings': embed1
                }
            else:
                return logits


class TripletNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        dropout: float = 0.2,
        margin: float = 1.0
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.margin = margin
        
        self.encoder = self._build_encoder(embedding_dim, dropout)
        
        self._initialize_weights()
    
    def _build_encoder(self, embedding_dim: int, dropout: float) -> nn.Sequential:
        from .lightweight_cnn import DepthwiseSeparableConv, SEBlock
        
        layers = []
        
        layers.extend([
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        ])
        
        layers.append(DepthwiseSeparableConv(32, 64, stride=1))
        layers.append(DepthwiseSeparableConv(64, 128, stride=2))
        layers.append(SEBlock(128))
        
        layers.append(DepthwiseSeparableConv(128, 256, stride=2))
        layers.append(SEBlock(256))
        
        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        ])
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_embed = F.normalize(self.encoder(anchor), p=2, dim=1)
        positive_embed = F.normalize(self.encoder(positive), p=2, dim=1)
        negative_embed = F.normalize(self.encoder(negative), p=2, dim=1)
        
        return anchor_embed, positive_embed, negative_embed
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(x), p=2, dim=1)
    
    def compute_triplet_loss(
        self,
        anchor_embed: torch.Tensor,
        positive_embed: torch.Tensor,
        negative_embed: torch.Tensor
    ) -> torch.Tensor:
        d_pos = F.pairwise_distance(anchor_embed, positive_embed)
        d_neg = F.pairwise_distance(anchor_embed, negative_embed)
        
        loss = F.relu(d_pos - d_neg + self.margin)
        return loss.mean()
    
    def compute_similarity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        embed1 = self.get_embedding(x1)
        embed2 = self.get_embedding(x2)
        
        distance = F.pairwise_distance(embed1, embed2)
        similarity = 1.0 / (1.0 + distance)
        
        return similarity
