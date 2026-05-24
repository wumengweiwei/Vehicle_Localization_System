"""车辆定位系统全局配置。

建议：该模块尽量保持“零依赖”，方便在项目任何位置直接 import。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# 项目根目录（config.py 所在目录）
PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class CameraConfig:
    """相机参数配置（内参 + 安装信息）。"""

    # -------------------- 相机内参（临时默认值）--------------------
    # 焦距（像素单位），后续可用标定结果替换
    FOCAL_LENGTH_X: float = 750.0
    FOCAL_LENGTH_Y: float = 675.0

    # 主点/光心（像素坐标），此处按 720p: 1280x720 的中心设置
    CENTER_X: float = 640.0
    CENTER_Y: float = 360.0

    # -------------------- 相机安装信息 --------------------
    # 相机离地高度（米）
    CAMERA_HEIGHT: float = 1.5


@dataclass
class ModelConfig:
    """检测模型相关配置。"""

    # 模型权重文件路径（相对项目根目录）
    MODEL_PATH: str = "weights/YOLOv26best.pt"

    # 检测置信度阈值（越大越严格）
    CONF_THRESHOLD: float = 0.25

    @property
    def model_path_abs(self) -> Path:
        """模型文件绝对路径（用于实际加载权重）。"""

        return (PROJECT_ROOT / self.MODEL_PATH).resolve()


# 允许上传/处理的文件扩展名（统一用小写；判断时建议对文件名做 lower()）
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "mp4", "avi", "mov"}


@dataclass
class SystemConfig:
    """系统级配置。"""

    # 视频源：0 表示默认摄像头；也可以填写视频文件路径/网络流 URL
    VIDEO_SOURCE: int | str = 0

    # 临时上传目录
    UPLOAD_FOLDER: str = "uploads"

    # 是否开启 YOLOPv2 全景辅助预警模式
    USE_YOLOP: bool = True

    # 距离报警阈值（米）：小于该距离可触发报警逻辑
    WARN_DIST: float = 10.0
    
    # 密钥 (Flask Session)
    SECRET_KEY: str = "change-me-in-env"


# -------------------- 物理参数配置 --------------------
# 车型物理高度参考值（单位：米）
# 键名需对应 YOLO 模型输出的 class name (不区分大小写)
CLASS_HEIGHTS = {
    "car": 1.50,
    "van": 2.20,
    "truck": 3.00,
    "bus": 3.20,
    "pedestrian": 1.70,
    "person": 1.70,
    "cyclist": 1.75,
    "tram": 3.50,
    "misc": 1.50,  # 默认兜底
    # ---------- 答辩演示专用 ----------
    "toy_car": 0.15,  # 玩具车实际高度（米），用于单目测距
}


# -------------------- 便捷访问（可选）--------------------
# 以“单例风格”提供全局配置对象，便于直接：from config import CAMERA, MODEL, SYSTEM
CAMERA = CameraConfig()
MODEL = ModelConfig()
SYSTEM = SystemConfig()
