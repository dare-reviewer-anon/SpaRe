# model_utils/spare/__init__.py
import torch.nn as nn
from .config import SpaReConfig
from .cosine_codec import CosineCodecConfig, BlockwiseCosineCodec
from .shared_residual import SharedResidualConfig, SharedResidualFactorizer
from .controller import SpaReController, SpaReControllerConfig
from .hooks import SpaReGenerationHook, SpaReHookConfig, attach_spare_generate_to_model

__all__ = [
    "SpaReConfig",
    "CosineCodecConfig",
    "BlockwiseCosineCodec",
    "SharedResidualConfig",
    "SharedResidualFactorizer",
    "SpaReControllerConfig",
    "SpaReController",
    "SpaReHookConfig",
    "SpaReGenerationHook",
    "attach_spare_generate_to_model",
]


def attach_spare(model: nn.Module, enable: bool, image_hw=(32, 32), image_mask_fn=None):
    hook = SpaReGenerationHook.attach(
        model=model,
        enable=enable,
        image_hw=image_hw,
        image_mask_fn=image_mask_fn,
        strict_image_mask=True,
        force_use_cache=True,
    )
    attach_spare_generate_to_model(model, hook, method_name="spare_generate")
    return model
