"""单目视觉几何测距（核心模块）。

本模块实现一个非常常见的单目几何估计：
- 已知相机内参（fx, fy, cx, cy）
- 已知相机安装高度 H（相机中心到地面的高度，单位：米）
- 假设目标接触地面（车辆与地面接触，检测框底边近似落在地面接触点的像素位置）

则可以使用针孔相机模型 + 相似三角形关系，把“像素坐标”换算为“地面坐标系下的距离”。

注意：这是工程上常用的近似模型，对以下情况会变差：
- 路面有坡度/起伏
- 摄像机存在明显俯仰角但未建模
- 检测框底边不稳定（被遮挡、框不准、目标未接触地面等）
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

import config


class DistanceEstimator:
    """单目距离估计器。

    支持两种模式：
    1. Ground Contact (contact): 基于检测框底边与地面的接触点（假设路面平坦）。
    2. Physical Height (height): 基于检测框高度与目标真实高度的比例（假设目标未被遮挡）。
    """

    def __init__(
        self,
        fx: float | None = None,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        camera_height: float | None = None,
        ref_width: int = 1280,  # 内参对应的参考图像宽度
        ref_height: int = 720,  # 内参对应的参考图像高度
    ) -> None:
        cam = config.CAMERA
        self.fx = float(cam.FOCAL_LENGTH_X if fx is None else fx)
        self.fy = float(cam.FOCAL_LENGTH_Y if fy is None else fy)
        self.cx = float(cam.CENTER_X if cx is None else cx)
        self.cy = float(cam.CENTER_Y if cy is None else cy)
        self.H = float(cam.CAMERA_HEIGHT if camera_height is None else camera_height)
        
        self.ref_w = float(ref_width)
        self.ref_h = float(ref_height)

    def calculate(
        self,
        bbox_xywh: Tuple[float, float, float, float] | np.ndarray,
        image_shape: Tuple[int, int] | None = None,
        obj_height: float | None = None,  # 目标真实高度（米），用于 'height' 模式
        method: str = "contact",  # 'contact' or 'height'
    ) -> Dict[str, float]:
        """计算三维信息。

        Args:
            bbox_xywh: (cx, cy, w, h)
            image_shape: (height, width) 当前图像的分辨率，用于动态缩放内参。
            obj_height: 目标物理高度（米），当 method='height' 时必须提供。
            method: 测距方法。
        """
        arr = np.asarray(bbox_xywh, dtype=float).reshape(-1)
        x_center, y_center, width, height = map(float, arr.tolist())

        if height <= 0:
            return {"z": float("nan"), "x": float("nan"), "azimuth": float("nan")}

        # -------------------- 动态内参缩放 --------------------
        fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        
        # 如果传入了当前图像尺寸，且与参考尺寸不同，则缩放内参
        if image_shape is not None:
            curr_h, curr_w = image_shape[:2]
            if curr_w != self.ref_w or curr_h != self.ref_h:
                sx = curr_w / self.ref_w
                sy = curr_h / self.ref_h
                fx *= sx
                fy *= sy
                cx *= sx
                cy *= sy

        # -------------------- Step 1: 计算 Z (纵向距离) --------------------
        Z = float("nan")

        if method == "height" and obj_height is not None and obj_height > 0:
            # 公式：Z = (fy * H_obj) / h_pixel
            Z = (fy * obj_height) / height
        else:
            # 默认回退到 contact 方法（接触点）
            # y_bottom = y_center + height / 2.0
            y_bottom = y_center + height * 0.5
            denom = y_bottom - cy
            # 简单的防除零
            if abs(denom) < 1e-5:
                denom = 1e-5 if denom >= 0 else -1e-5
            
            Z = (fy * self.H) / denom

        # -------------------- Step 2: 计算 X (横向距离) --------------------
        # X = (x - cx) * Z / fx
        # 只在 Z 有效时计算
        if np.isfinite(Z) and Z > 0:
            X = (x_center - cx) * Z / fx
            azimuth_deg = float(np.degrees(np.arctan2(X, Z)))
        else:
            X = float("nan")
            azimuth_deg = float("nan")

        return {"z": float(Z), "x": float(X), "azimuth": azimuth_deg}


if __name__ == "__main__":
    # 最小自检：随便给一个 bbox，看看输出是否为合理数值
    est = DistanceEstimator()

    # 假设目标在画面右下方，bbox 高度较大 => 距离应更近
    demo_bbox = (800.0, 420.0, 200.0, 300.0)
    result = est.calculate(demo_bbox)
    print("demo_bbox:", demo_bbox)
    print("result:", result)
