#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
兼容旧版 LeRobot 的数据集特征工具。

当前 AlohaMini 分支缺少：
    lerobot.utils.feature_utils

这里提供摄像头数据采集所需的：
    hw_to_dataset_features
    build_dataset_frame
"""

from __future__ import annotations

from typing import Any

import numpy as np


def hw_to_dataset_features(
    hw_features: dict[str, Any],
    prefix: str,
    use_video: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    把 Robot 的硬件特征转换成 LeRobotDataset features。

    硬件特征示例：
        {
            "arm_left_shoulder_pan.pos": float,
            "forward": (480, 640, 3),
        }

    转换结果：
        action
        observation.state
        observation.images.forward
    """
    dataset_features: dict[str, dict[str, Any]] = {}

    scalar_names: list[str] = []
    camera_features: dict[str, tuple[int, int, int]] = {}

    for name, feature in hw_features.items():
        if isinstance(feature, tuple):
            if len(feature) != 3:
                raise ValueError(
                    f"摄像头特征 {name} 的 shape 无效：{feature}"
                )

            camera_features[name] = (
                int(feature[0]),
                int(feature[1]),
                int(feature[2]),
            )
        else:
            scalar_names.append(name)

    if scalar_names:
        state_key = (
            "action"
            if prefix == "action"
            else f"{prefix}.state"
        )

        dataset_features[state_key] = {
            "dtype": "float32",
            "shape": (len(scalar_names),),
            "names": scalar_names,
        }

    for camera_name, shape in camera_features.items():
        dataset_features[
            f"{prefix}.images.{camera_name}"
        ] = {
            "dtype": "video" if use_video else "image",
            "shape": shape,
            "names": [
                "height",
                "width",
                "channels",
            ],
            "info": {
                "is_depth_map": shape[2] == 1,
            },
        }

    return dataset_features


def build_dataset_frame(
    dataset_features: dict[str, dict[str, Any]],
    values: dict[str, Any],
    prefix: str,
) -> dict[str, Any]:
    """
    根据 dataset features 构造一帧 LeRobotDataset 数据。
    """
    frame: dict[str, Any] = {}

    scalar_key = (
        "action"
        if prefix == "action"
        else f"{prefix}.state"
    )

    scalar_feature = dataset_features.get(scalar_key)

    if scalar_feature is not None:
        names = scalar_feature.get("names", [])

        if not isinstance(names, (list, tuple)):
            raise TypeError(
                f"{scalar_key} 的 names 格式无效：{type(names)}"
            )

        missing = [
            name
            for name in names
            if name not in values
        ]

        if missing:
            raise KeyError(
                f"{scalar_key} 缺少字段：{missing}"
            )

        frame[scalar_key] = np.asarray(
            [
                float(values[name])
                for name in names
            ],
            dtype=np.float32,
        )

    image_prefix = f"{prefix}.images."

    for feature_key, feature in dataset_features.items():
        if not feature_key.startswith(image_prefix):
            continue

        camera_name = feature_key[len(image_prefix):]

        if camera_name not in values:
            raise KeyError(
                f"缺少摄像头画面：{camera_name}"
            )

        image = np.asarray(values[camera_name])

        expected_shape = tuple(feature.get("shape", ()))

        if expected_shape and image.shape != expected_shape:
            raise ValueError(
                f"摄像头 {camera_name} 图像尺寸不匹配："
                f"actual={image.shape}, "
                f"expected={expected_shape}"
            )

        frame[feature_key] = image

    return frame
