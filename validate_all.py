"""
综合验证脚本
检查所有模块的语法和导入
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 70)
print("系统模块综合验证")
print("=" * 70)

failed_modules = []
passed_modules = []

def test_import(module_name, description):
    try:
        __import__(module_name)
        print(f"  ✓ {description}")
        passed_modules.append(module_name)
        return True
    except Exception as e:
        print(f"  ✗ {description}: {e}")
        failed_modules.append((module_name, str(e)))
        return False

print("\n1. 检查基础模块...")
test_import('config', '配置模块 (config)')
test_import('utils.logger', '日志模块 (utils.logger)')
test_import('utils.metrics', '指标模块 (utils.metrics)')
test_import('utils.data_utils', '数据工具 (utils.data_utils)')

print("\n2. 检查模型模块...")
test_import('models.lightweight_cnn', '轻量级CNN (models.lightweight_cnn)')
test_import('models.lstm_model', 'LSTM模型 (models.lstm_model)')
test_import('models.hybrid_model', '混合模型 (models.hybrid_model)')
test_import('models.model_utils', '模型工具 (models.model_utils)')

print("\n3. 检查特征提取模块...")
test_import('feature_extraction.trajectory_extractor', '轨迹提取 (feature_extraction.trajectory_extractor)')
test_import('feature_extraction.preprocessor', '数据预处理 (feature_extraction.preprocessor)')
test_import('feature_extraction.augmentation', '数据增强 (feature_extraction.augmentation)')

print("\n4. 检查联邦学习模块...")
test_import('federated_learning.server', '联邦服务器 (federated_learning.server)')
test_import('federated_learning.client', '联邦客户端 (federated_learning.client)')
test_import('federated_learning.aggregator', '聚合器 (federated_learning.aggregator)')
test_import('federated_learning.communication', '通信模块 (federated_learning.communication)')

print("\n5. 检查迁移学习模块...")
test_import('transfer_learning.transfer_learning', '迁移学习管理 (transfer_learning.transfer_learning)')
test_import('transfer_learning.few_shot_learning', '小样本学习 (transfer_learning.few_shot_learning)')
test_import('transfer_learning.domain_adaptation', '领域自适应 (transfer_learning.domain_adaptation)')

print("\n6. 检查验证模块...")
test_import('verification.handwriting_verifier', '笔迹验证 (verification.handwriting_verifier)')
test_import('verification.style_transfer', '风格迁移 (verification.style_transfer)')
test_import('verification.realtime_processor', '实时处理 (verification.realtime_processor)')

print("\n7. 检查边缘部署模块...")
test_import('edge_deployment.raspberry_optimizer', '树莓派优化 (edge_deployment.raspberry_optimizer)')
test_import('edge_deployment.model_converter', '模型转换 (edge_deployment.model_converter)')
test_import('edge_deployment.performance_benchmark', '性能基准 (edge_deployment.performance_benchmark)')

print("\n8. 检查示例模块...")
test_import('examples', '示例模块 (examples)')

print("\n" + "=" * 70)
print("验证结果汇总")
print("=" * 70)

print(f"\n通过: {len(passed_modules)} 个模块")
print(f"失败: {len(failed_modules)} 个模块")

if failed_modules:
    print("\n失败的模块详情:")
    for module, error in failed_modules:
        print(f"  - {module}: {error}")
else:
    print("\n✓ 所有模块导入成功!")

print("\n9. 检查关键代码文件语法...")

python_files = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'venv', 'env']]
    for f in files:
        if f.endswith('.py'):
            python_files.append(os.path.join(root, f))

syntax_errors = []
for py_file in python_files:
    try:
        with open(py_file, 'r', encoding='utf-8') as f:
            content = f.read()
        compile(content, py_file, 'exec')
    except SyntaxError as e:
        syntax_errors.append((py_file, str(e)))
    except Exception as e:
        syntax_errors.append((py_file, str(e)))

if syntax_errors:
    print(f"\n发现 {len(syntax_errors)} 个语法错误:")
    for f, e in syntax_errors:
        print(f"  - {f}: {e}")
else:
    print(f"\n✓ 所有 {len(python_files)} 个Python文件语法检查通过!")

print("\n" + "=" * 70)
print("验证完成!")
print("=" * 70)

if failed_modules or syntax_errors:
    print("\n⚠ 系统存在一些问题需要修复")
    sys.exit(1)
else:
    print("\n✓ 系统验证全部通过!")
    print("\n下一步可以运行:")
    print("  python test_system.py  - 测试系统基本功能")
    print("  python main_stable.py --mode demo  - 运行演示模式")
    sys.exit(0)
