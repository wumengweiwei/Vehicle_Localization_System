from datetime import datetime
from typing import Optional

from flask_login import UserMixin
from sqlalchemy import String, Float, Text, ForeignKey, TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.db import db

class User(UserMixin, db.Model):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), default="user")  # 'admin' or 'user'
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now)


class CameraIntrinsic(db.Model):
    __tablename__ = "camera_intrinsics"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), default="Default Camera")
    
    # 内参
    fx: Mapped[float] = mapped_column(Float, nullable=False)
    fy: Mapped[float] = mapped_column(Float, nullable=False)
    cx: Mapped[float] = mapped_column(Float, nullable=False)
    cy: Mapped[float] = mapped_column(Float, nullable=False)
    
    # 畸变参数 (k1, k2, p1, p2, k3) - 可选
    dist_coeffs: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # Store as CSV string or JSON
    
    # 物理安装高度
    camera_height: Mapped[float] = mapped_column(Float, default=1.5)

    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now)


class DetectionLog(db.Model):
    __tablename__ = "detection_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now)
    
    # 原始媒体路径
    media_path: Mapped[str] = mapped_column(String(255), nullable=True)
    media_type: Mapped[str] = mapped_column(String(20), default="image") # image/video
    
    # 检测结果概要 (JSON string)
    result_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    # 关联用户 (谁上传/检测的)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    
    # 关联相机参数 (使用哪个相机参数检测的)
    camera_id: Mapped[Optional[int]] = mapped_column(ForeignKey("camera_intrinsics.id"), nullable=True)


class SystemConfigEntry(db.Model):
    __tablename__ = "system_config"
    id: Mapped[int] = mapped_column(primary_key=True)
    setting_key: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    setting_value: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now, onupdate=datetime.now)


class VehicleClass(db.Model):
    """车型物理参数表：存储各类目标的物理高度参考值，用于单目测距核心计算。"""
    __tablename__ = "vehicle_classes"

    id: Mapped[int] = mapped_column(primary_key=True)
    class_name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    physical_height: Mapped[float] = mapped_column(Float, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now, onupdate=datetime.now)


class AlertRule(db.Model):
    """报警规则表：存储系统各类安全预警的阈值参数。"""
    __tablename__ = "alert_rules"

    id: Mapped[int] = mapped_column(primary_key=True)
    rule_name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    rule_value: Mapped[float] = mapped_column(Float, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(default=True)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.now, onupdate=datetime.now)
