"""
笔迹验证与风格迁移示例脚本
演示如何使用验证模块进行用户身份验证和风格迁移生成
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils.logger import get_logger
from verification.handwriting_verifier import (
    HandwritingVerifier, VerificationConfig, VerificationResult
)
from verification.style_transfer import StyleTransfer, StyleTransferConfig
from verification.realtime_processor import RealTimeProcessor, RealTimeConfig


logger = get_logger(__name__)


def generate_dummy_image(num_samples: int = 1, size: Tuple[int, int] = (128, 128)) -> torch.Tensor:
    images = []
    for _ in range(num_samples):
        noise = torch.randn(1, 1, *size) * 0.1
        base = torch.zeros(1, 1, *size)
        
        center_x, center_y = size[0] // 2, size[1] // 2
        for x in range(max(0, center_x - 20), min(size[0], center_x + 20)):
            for y in range(max(0, center_y - 10), min(size[1], center_y + 10)):
                if (x - center_x) ** 2 + (y - center_y) ** 2 < 15 ** 2:
                    base[0, 0, x, y] = 0.8
        
        images.append(base + noise)
    
    if num_samples == 1:
        return images[0]
    else:
        return torch.cat(images, dim=0)


def generate_dummy_trajectory(num_samples: int = 1, length: int = 100) -> torch.Tensor:
    trajectories = []
    for _ in range(num_samples):
        traj = torch.zeros(length, 7)
        
        t = torch.linspace(0, 2 * np.pi, length)
        traj[:, 0] = 50 + 30 * torch.cos(t)
        traj[:, 1] = 50 + 20 * torch.sin(t)
        
        traj[:, 2] = torch.gradient(traj[:, 0])[0]
        traj[:, 3] = torch.gradient(traj[:, 1])[0]
        
        traj[:, 4] = torch.atan2(traj[:, 3], traj[:, 2])
        
        traj[:, 5] = torch.gradient(traj[:, 2])[0]
        traj[:, 6] = 0.8 + 0.2 * torch.rand(length)
        
        trajectories.append(traj.unsqueeze(0))
    
    if num_samples == 1:
        return trajectories[0]
    else:
        return torch.cat(trajectories, dim=0)


def demo_handwriting_verification():
    logger.info("=" * 60)
    logger.info("手写笔迹验证示例")
    logger.info("=" * 60)
    
    verifier_config = VerificationConfig(
        embedding_dim=128,
        threshold=0.85,
        use_dynamic_threshold=True,
        similarity_method='cosine',
        image_weight=0.6,
        trajectory_weight=0.4
    )
    
    verifier = HandwritingVerifier(verifier_config)
    
    logger.info("\n注册用户 'user_001'...")
    user1_images = [generate_dummy_image() for _ in range(5)]
    user1_trajectories = [generate_dummy_trajectory() for _ in range(5)]
    
    success = verifier.register_user(
        user_id='user_001',
        image_inputs=user1_images,
        trajectory_inputs=user1_trajectories
    )
    
    if success:
        logger.info(f"用户 'user_001' 注册成功，样本数: 5")
    else:
        logger.error("用户注册失败")
    
    logger.info("\n注册用户 'user_002'...")
    user2_images = [generate_dummy_image() for _ in range(3)]
    
    success = verifier.register_user(
        user_id='user_002',
        image_inputs=user2_images
    )
    
    if success:
        logger.info(f"用户 'user_002' 注册成功，样本数: 3")
    
    logger.info("\n已注册用户列表:")
    for user in verifier.get_registered_users():
        logger.info(f"  - {user}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 1: 真实用户验证 (user_001 验证自己的笔迹)")
    logger.info("-" * 60)
    
    query_image = generate_dummy_image()
    query_trajectory = generate_dummy_trajectory()
    
    result = verifier.verify(
        user_id='user_001',
        image_input=query_image,
        trajectory_input=query_trajectory,
        return_details=True
    )
    
    logger.info(f"验证结果:")
    logger.info(f"  是否通过: {result.is_verified}")
    logger.info(f"  相似度分数: {result.similarity_score:.4f}")
    logger.info(f"  阈值: {result.threshold:.4f}")
    logger.info(f"  置信度: {result.confidence:.4f}")
    
    if result.details:
        logger.info(f"  详细信息:")
        if 'image_similarity' in result.details:
            logger.info(f"    图像相似度: {result.details['image_similarity']:.4f}")
        if 'trajectory_similarity' in result.details:
            logger.info(f"    轨迹相似度: {result.details['trajectory_similarity']:.4f}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 2: 攻击者验证 (user_002 尝试伪装 user_001)")
    logger.info("-" * 60)
    
    attacker_image = generate_dummy_image()
    attacker_trajectory = generate_dummy_trajectory()
    
    result_impostor = verifier.verify(
        user_id='user_001',
        image_input=attacker_image,
        trajectory_input=attacker_trajectory,
        return_details=True
    )
    
    logger.info(f"验证结果:")
    logger.info(f"  是否通过: {result_impostor.is_verified}")
    logger.info(f"  相似度分数: {result_impostor.similarity_score:.4f}")
    logger.info(f"  阈值: {result_impostor.threshold:.4f}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 3: 批量验证")
    logger.info("-" * 60)
    
    batch_images = [generate_dummy_image() for _ in range(5)]
    batch_results = verifier.batch_verify(
        user_id='user_001',
        image_inputs=batch_images
    )
    
    logger.info(f"批量验证结果 ({len(batch_results)} 个样本):")
    for i, r in enumerate(batch_results):
        status = "✓ 通过" if r.is_verified else "✗ 拒绝"
        logger.info(f"  样本 {i+1}: {status} (相似度: {r.similarity_score:.4f})")
    
    return verifier


def demo_verifier_training():
    logger.info("\n" + "=" * 60)
    logger.info("验证器训练示例")
    logger.info("=" * 60)
    
    verifier = HandwritingVerifier()
    
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples: int = 100):
            self.num_samples = num_samples
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            image = generate_dummy_image().squeeze(0)
            trajectory = generate_dummy_trajectory()
            label = torch.tensor(idx % 10)
            return image, trajectory, label
    
    dataset = SimpleDataset(num_samples=100)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)
    val_loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False)
    
    logger.info("\n开始训练验证器特征提取器...")
    history = verifier.train(
        train_loader=train_loader,
        num_epochs=3,
        learning_rate=1e-3,
        val_loader=val_loader
    )
    
    logger.info("\n训练历史:")
    for epoch in range(len(history['train_loss'])):
        train_loss = history['train_loss'][epoch]
        train_acc = history['train_acc'][epoch]
        val_loss = history['val_loss'][epoch] if history['val_loss'] else None
        val_acc = history['val_acc'][epoch] if history['val_acc'] else None
        
        log_str = f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}"
        if val_loss is not None:
            log_str += f", Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}"
        logger.info(log_str)
    
    return verifier


def demo_style_transfer():
    logger.info("\n" + "=" * 60)
    logger.info("风格迁移示例")
    logger.info("=" * 60)
    
    style_config = StyleTransferConfig(
        content_weight=1.0,
        style_weight=100000.0,
        style_transfer_strength=0.7,
        use_adain=True
    )
    
    style_transfer = StyleTransfer(style_config)
    
    logger.info("\n注册风格模板...")
    
    style1_images = [generate_dummy_image() for _ in range(3)]
    success1 = style_transfer.register_style('style_cursive', style1_images)
    if success1:
        logger.info("  ✓ 注册风格: style_cursive (草书)")
    
    style2_images = [generate_dummy_image() for _ in range(2)]
    success2 = style_transfer.register_style('style_print', style2_images)
    if success2:
        logger.info("  ✓ 注册风格: style_print (印刷体)")
    
    logger.info(f"\n已注册风格: {style_transfer.get_registered_styles()}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 1: 使用已注册风格进行迁移")
    logger.info("-" * 60)
    
    content_image = generate_dummy_image()
    logger.info(f"内容图像形状: {content_image.shape}")
    
    stylized_image = style_transfer.transfer_style(
        content_image=content_image,
        style_id='style_cursive',
        alpha=0.7
    )
    
    logger.info(f"风格迁移后图像形状: {stylized_image.shape}")
    logger.info(f"风格迁移强度: alpha=0.7")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 2: 使用风格图像直接迁移")
    logger.info("-" * 60)
    
    style_image = generate_dummy_image()
    
    stylized_image2 = style_transfer.transfer_style(
        content_image=content_image,
        style_image=style_image,
        alpha=0.5
    )
    
    logger.info(f"直接风格迁移完成，alpha=0.5")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 3: 风格融合")
    logger.info("-" * 60)
    
    blended_image = style_transfer.blend_styles(
        content_image=content_image,
        style_ids=['style_cursive', 'style_print'],
        weights=[0.6, 0.4],
        alpha=0.7
    )
    
    logger.info(f"风格融合完成: 60% 草书 + 40% 印刷体")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 4: 风格插值")
    logger.info("-" * 60)
    
    interpolated_images = style_transfer.interpolate_styles(
        content_image=content_image,
        style_id_1='style_cursive',
        style_id_2='style_print',
        num_steps=5,
        alpha=0.7
    )
    
    logger.info(f"风格插值完成，生成 {len(interpolated_images)} 个中间风格")
    for i, img in enumerate(interpolated_images):
        logger.info(f"  插值步骤 {i+1}: 图像形状 {img.shape}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 5: 批量风格迁移")
    logger.info("-" * 60)
    
    content_images = [generate_dummy_image() for _ in range(3)]
    
    batch_results = style_transfer.batch_transfer(
        content_images=content_images,
        style_id='style_cursive',
        alpha=0.7
    )
    
    logger.info(f"批量风格迁移完成，处理了 {len(batch_results)} 张图像")
    
    return style_transfer


def demo_real_time_processor():
    logger.info("\n" + "=" * 60)
    logger.info("实时处理器示例")
    logger.info("=" * 60)
    
    verifier = HandwritingVerifier()
    style_transfer = StyleTransfer()
    
    rt_config = RealTimeConfig(
        fps=30,
        frame_width=640,
        frame_height=480,
        buffer_size=100,
        min_trajectory_length=10
    )
    
    processor = RealTimeProcessor(
        config=rt_config,
        verifier=verifier,
        style_transfer=style_transfer
    )
    
    def on_frame_callback(frame):
        logger.debug(f"收到帧，形状: {frame.shape}")
    
    def on_verification_callback(result, user_id):
        status = "✓ 验证通过" if result.is_verified else "✗ 验证拒绝"
        logger.info(f"[回调] 用户 {user_id}: {status} (相似度: {result.similarity_score:.4f})")
    
    processor.add_callback('on_frame', on_frame_callback)
    processor.add_callback('on_verification', on_verification_callback)
    
    logger.info("\n处理器配置信息:")
    logger.info(f"  目标 FPS: {rt_config.fps}")
    logger.info(f"  帧尺寸: {rt_config.frame_width}x{rt_config.frame_height}")
    logger.info(f"  缓冲区大小: {rt_config.buffer_size}")
    logger.info(f"  最小轨迹长度: {rt_config.min_trajectory_length}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 1: 单帧图像处理")
    logger.info("-" * 60)
    
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    result = processor.process_image(
        image=dummy_frame,
        extract_trajectory=True,
        verify=False,
        apply_style=False
    )
    
    logger.info(f"图像处理结果:")
    if 'trajectory' in result:
        traj = result['trajectory']
        if traj:
            logger.info(f"  提取轨迹点数: {len(traj)}")
        else:
            logger.info(f"  未检测到轨迹")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 2: 用户注册与验证 (模拟)")
    logger.info("-" * 60)
    
    user_id = 'demo_user'
    sample_image = generate_dummy_image().squeeze().numpy()
    sample_image = (sample_image * 255).astype(np.uint8)
    
    logger.info("注册用户...")
    if processor.verifier:
        sample_images = [generate_dummy_image() for _ in range(3)]
        processor.verifier.register_user(user_id, sample_images)
        logger.info(f"用户 '{user_id}' 注册成功")
        
        query_image = generate_dummy_image()
        verify_result = processor.verifier.verify(user_id, query_image)
        logger.info(f"验证结果: 通过={verify_result.is_verified}, 分数={verify_result.similarity_score:.4f}")
    
    logger.info("\n" + "-" * 60)
    logger.info("测试 3: 性能统计")
    logger.info("-" * 60)
    
    stats = processor.get_performance_stats()
    logger.info(f"性能统计:")
    logger.info(f"  FPS: {stats['fps']:.1f}")
    logger.info(f"  推理时间: {stats['inference_time_ms']:.2f} ms")
    logger.info(f"  预处理时间: {stats['preprocess_time_ms']:.2f} ms")
    logger.info(f"  总帧数: {stats['total_frames']}")
    
    return processor


def main():
    logger.info("\n" + "=" * 60)
    logger.info("笔迹验证与风格迁移模块演示")
    logger.info("=" * 60)
    
    demo_handwriting_verification()
    
    demo_verifier_training()
    
    demo_style_transfer()
    
    demo_real_time_processor()
    
    logger.info("\n" + "=" * 60)
    logger.info("演示完成！")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
