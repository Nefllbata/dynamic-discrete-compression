"""Split-specific torchvision image transform builders."""

from __future__ import annotations

from torchvision import transforms


def build_train_transform(image_size: int = 128) -> transforms.Compose:
    """Build the augmentation pipeline used by the training split.

    Args:
        image_size: Square output height and width in pixels.

    Returns:
        A composition of random resized cropping, horizontal flipping, and
        conversion to a floating-point tensor in the ``[0, 1]`` range.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )


def build_eval_transform(image_size: int = 128) -> transforms.Compose:
    """Build the deterministic image pipeline used by evaluation splits.

    Args:
        image_size: Square output height and width in pixels. The shorter image
            edge is first resized to nine eighths of this value.

    Returns:
        A composition of resizing, center cropping, and conversion to a
        floating-point tensor in the ``[0, 1]`` range.
    """
    resize_size = round(image_size * 9 / 8)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )


def build_transforms(image_size: int = 128) -> dict[str, transforms.Compose]:
    """Build transform pipelines for all three dataset splits.

    Args:
        image_size: Square output height and width in pixels.

    Returns:
        A mapping containing the randomized ``train`` pipeline and deterministic
        ``val`` and ``test`` pipelines. No pipeline applies normalization.
    """
    return {
        "train": build_train_transform(image_size),
        "val": build_eval_transform(image_size),
        "test": build_eval_transform(image_size),
    }
