import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass


@dataclass
class CNNConfig:
    input_channels: int = 1
    input_height: int = 128
    input_width: int = 128
    num_classes: int = 10
    dropout: float = 0.2
    use_se: bool = True
    se_reduction: int = 4


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_channels,
            bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1,
            padding=0, bias=False
        )
        
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x


class SEBlock(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 4):
        super().__init__()
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        reduced_channels = max(1, in_channels // reduction)
        
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=True)
        
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.size()
        
        y = self.global_pool(x)
        
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        
        return x * y.expand_as(x)


class InvertedResidual(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 6,
        use_se: bool = True
    ):
        super().__init__()
        
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        hidden_dim = int(round(in_channels * expand_ratio))
        
        layers = []
        
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        
        layers.extend([
            nn.Conv2d(
                hidden_dim, hidden_dim,
                kernel_size=3, stride=stride,
                padding=1, groups=hidden_dim,
                bias=False
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        
        if use_se:
            layers.append(SEBlock(hidden_dim))
        
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class LightweightCNN(nn.Module):
    def __init__(self, config: Optional[CNNConfig] = None):
        super().__init__()
        
        self.config = config or CNNConfig()
        
        self.features = self._build_features()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        with torch.no_grad():
            dummy_input = torch.randn(
                1, self.config.input_channels,
                self.config.input_height, self.config.input_width
            )
            features = self.features(dummy_input)
            features = self.avgpool(features)
            self.feature_dim = features.numel() // features.size(0)
        
        self.classifier = nn.Sequential(
            nn.Dropout(self.config.dropout),
            nn.Linear(self.feature_dim, self.config.num_classes)
        )
        
        self._initialize_weights()
    
    def _build_features(self) -> nn.Sequential:
        layers = []
        
        in_channels = self.config.input_channels
        
        layers.extend([
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        ])
        in_channels = 32
        
        layers.append(InvertedResidual(in_channels, 16, stride=1, expand_ratio=1, use_se=self.config.use_se))
        in_channels = 16
        
        layers.append(InvertedResidual(in_channels, 24, stride=2, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(24, 24, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 24
        
        layers.append(InvertedResidual(in_channels, 32, stride=2, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(32, 32, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(32, 32, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 32
        
        layers.append(InvertedResidual(in_channels, 64, stride=2, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(64, 64, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(64, 64, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(64, 64, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 64
        
        layers.append(InvertedResidual(in_channels, 96, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(96, 96, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(96, 96, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 96
        
        layers.append(InvertedResidual(in_channels, 160, stride=2, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(160, 160, stride=1, expand_ratio=6, use_se=self.config.use_se))
        layers.append(InvertedResidual(160, 160, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 160
        
        layers.append(InvertedResidual(in_channels, 320, stride=1, expand_ratio=6, use_se=self.config.use_se))
        in_channels = 320
        
        layers.extend([
            nn.Conv2d(in_channels, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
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
        x: torch.Tensor,
        return_features: bool = False
    ) -> torch.Tensor:
        features = self.features(x)
        features = self.avgpool(features)
        features = torch.flatten(features, 1)
        
        logits = self.classifier(features)
        
        if return_features:
            return {'logits': logits, 'features': features}
        else:
            return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        features = self.avgpool(features)
        return torch.flatten(features, 1)
    
    def get_feature_channels(self) -> int:
        return self.feature_dim


class MobileNetV1Block(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1
    ):
        super().__init__()
        
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SqueezeNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            
            self._make_fire(64, 16, 64, 64),
            self._make_fire(128, 16, 64, 64),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            
            self._make_fire(128, 32, 128, 128),
            self._make_fire(256, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            
            self._make_fire(256, 48, 192, 192),
            self._make_fire(384, 48, 192, 192),
            self._make_fire(384, 64, 256, 256),
            self._make_fire(512, 64, 256, 256),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self._initialize_weights()
    
    def _make_fire(
        self,
        in_channels: int,
        squeeze_channels: int,
        expand1x1_channels: int,
        expand3x3_channels: int
    ) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.ModuleDict({
                'expand1x1': nn.Sequential(
                    nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1),
                    nn.ReLU(inplace=True)
                ),
                'expand3x3': nn.Sequential(
                    nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True)
                )
            })
        )
    
    def _forward_fire(self, x: torch.Tensor, fire_module: nn.Sequential) -> torch.Tensor:
        x = fire_module[0](x)
        x = fire_module[1](x)
        
        expand1x1 = fire_module[2]['expand1x1'](x)
        expand3x3 = fire_module[2]['expand3x3'](x)
        
        return torch.cat([expand1x1, expand3x3], 1)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features[0](x)
        x = self.features[1](x)
        x = self.features[2](x)
        
        x = self._forward_fire(x, self.features[3])
        x = self._forward_fire(x, self.features[4])
        x = self.features[5](x)
        
        x = self._forward_fire(x, self.features[6])
        x = self._forward_fire(x, self.features[7])
        x = self.features[8](x)
        
        x = self._forward_fire(x, self.features[9])
        x = self._forward_fire(x, self.features[10])
        x = self._forward_fire(x, self.features[11])
        x = self._forward_fire(x, self.features[12])
        
        x = self.classifier(x)
        
        return torch.flatten(x, 1)


class ShuffleNetV2Block(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1
    ):
        super().__init__()
        
        self.stride = stride
        
        if stride == 2:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.ReLU(inplace=True)
            )
            branch2_in = in_channels
        else:
            self.branch1 = None
            branch2_in = in_channels // 2
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(branch2_in, out_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, stride=stride, padding=1, groups=out_channels // 2, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        
        return self._channel_shuffle(out, 2)
    
    def _channel_shuffle(self, x: torch.Tensor, groups: int) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        channels_per_group = channels // groups
        
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        
        return x


class ShuffleNetV2(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        width_multiplier: float = 1.0
    ):
        super().__init__()
        
        stages_repeats = [4, 8, 4]
        stages_out_channels = [24, 116, 232, 464, 1024]
        
        stages_out_channels = [
            int(c * width_multiplier) if c != 1024 else c
            for c in stages_out_channels
        ]
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, stages_out_channels[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[0]),
            nn.ReLU(inplace=True)
        )
        
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.stage2 = self._make_stage(
            stages_out_channels[0], stages_out_channels[1],
            stages_repeats[0]
        )
        self.stage3 = self._make_stage(
            stages_out_channels[1], stages_out_channels[2],
            stages_repeats[1]
        )
        self.stage4 = self._make_stage(
            stages_out_channels[2], stages_out_channels[3],
            stages_repeats[2]
        )
        
        self.conv5 = nn.Sequential(
            nn.Conv2d(stages_out_channels[3], stages_out_channels[4], kernel_size=1, bias=False),
            nn.BatchNorm2d(stages_out_channels[4]),
            nn.ReLU(inplace=True)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(stages_out_channels[4], num_classes)
        
        self._initialize_weights()
    
    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        repeats: int
    ) -> nn.Sequential:
        modules = []
        modules.append(ShuffleNetV2Block(in_channels, out_channels, stride=2))
        
        for _ in range(repeats - 1):
            modules.append(ShuffleNetV2Block(out_channels, out_channels, stride=1))
        
        return nn.Sequential(*modules)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.conv5(x)
        x = self.avgpool(x)
        
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x
