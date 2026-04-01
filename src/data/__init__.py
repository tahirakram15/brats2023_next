from .transforms import get_inference_transforms, get_train_transforms, get_val_transforms


def get_test_transforms(cfg=None):
    return get_inference_transforms(cfg)


__all__ = [
    "get_train_transforms",
    "get_val_transforms",
    "get_inference_transforms",
    "get_test_transforms",
]
