"""
示例脚本目录
"""

from .example_federated import (
    demo_fedavg,
    demo_fedprox,
    demo_aggregation_methods,
    create_client_dataloaders
)

from .example_verification import (
    demo_handwriting_verification,
    demo_verifier_training,
    demo_style_transfer,
    demo_real_time_processor,
    generate_dummy_image,
    generate_dummy_trajectory
)

from .example_deployment import (
    demo_raspberry_device_specs,
    demo_model_optimization,
    demo_model_conversion,
    demo_deployment_package,
    demo_performance_benchmark,
    demo_model_comparison,
    create_test_model
)

from .example_transfer_learning import (
    demo_transfer_learning_manager,
    demo_few_shot_learning,
    demo_domain_adaptation,
    demo_small_sample_solution,
    create_data_loader,
    create_dummy_dataset
)

__all__ = [
    'demo_fedavg',
    'demo_fedprox',
    'demo_aggregation_methods',
    'create_client_dataloaders',
    'demo_handwriting_verification',
    'demo_verifier_training',
    'demo_style_transfer',
    'demo_real_time_processor',
    'generate_dummy_image',
    'generate_dummy_trajectory',
    'demo_raspberry_device_specs',
    'demo_model_optimization',
    'demo_model_conversion',
    'demo_deployment_package',
    'demo_performance_benchmark',
    'demo_model_comparison',
    'create_test_model',
    'demo_transfer_learning_manager',
    'demo_few_shot_learning',
    'demo_domain_adaptation',
    'demo_small_sample_solution',
    'create_data_loader',
    'create_dummy_dataset'
]
