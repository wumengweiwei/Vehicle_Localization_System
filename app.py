# ---- 在所有 import 之前，将 PyTorch 自带的 CUDA 12 DLL 注入系统搜索路径 ----
# 这样 onnxruntime-gpu 就能找到 cudnn/cublas/cudart 从而启用 CUDAExecutionProvider
import os as _os, sys as _sys
try:
    import torch as _torch
    _torch_lib = _os.path.join(_os.path.dirname(_torch.__file__), 'lib')
    if _os.path.isdir(_torch_lib):
        _os.add_dll_directory(_torch_lib)
        _os.environ['PATH'] = _torch_lib + ';' + _os.environ.get('PATH', '')
except Exception:
    pass
# ---- END CUDA DLL injection ----

import os
from urllib.parse import urlparse
from flask import Flask, redirect, url_for
from flask_login import LoginManager
from werkzeug.security import generate_password_hash

import config
from database.db import db
from database.models import User
from routes.auth import auth_bp
from routes.main import main_bp


def _load_env_file(path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file(config.PROJECT_ROOT / ".env")


def _default_database_url() -> str:
    db_path = (config.PROJECT_ROOT / "database" / "app.db").as_posix()
    return f"sqlite:///{db_path}"


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _create_mysql_database_if_needed(database_url: str) -> None:
    if not database_url.startswith("mysql"):
        return

    try:
        import pymysql
    except ImportError:
        return

    url = urlparse(database_url)
    db_name = url.path.lstrip("/")
    if not db_name:
        return

    conn = pymysql.connect(
        host=url.hostname or "localhost",
        port=url.port or 3306,
        user=url.username,
        password=url.password,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        conn.commit()
    finally:
        conn.close()


def create_app(config_name: str = "development"):
    app = Flask(__name__)
    
    # Load config
    database_url = os.environ.get("DATABASE_URL", _default_database_url())
    _create_mysql_database_if_needed(database_url)

    app.config['ENV_NAME'] = config_name
    app.config['SECRET_KEY'] = os.environ.get("SECRET_KEY", config.SYSTEM.SECRET_KEY)
    app.config['SQLALCHEMY_DATABASE_URI'] = database_url
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['UPLOAD_FOLDER'] = config.SYSTEM.UPLOAD_FOLDER
    config.SYSTEM.USE_YOLOP = _env_bool("USE_YOLOP", config.SYSTEM.USE_YOLOP)
    
    # Initialize DB
    db.init_app(app)
    
    # Initialize LoginManager
    login_manager = LoginManager()
    login_manager.login_view = 'auth.login'
    login_manager.init_app(app)
    
    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))
    
    # Register Blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    
    # Create DB Tables and Admin User
    with app.app_context():
        # Ensure upload folder exists
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Create Tables
        db.create_all()
        
        # Create Default Admin
        admin_username = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin")
        admin_password = os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin123")
        admin = db.session.execute(db.select(User).where(User.username == admin_username)).scalar_one_or_none()
        if not admin:
            print("Creating default admin user...")
            hashed_pw = generate_password_hash(admin_password)
            new_admin = User(username=admin_username, password_hash=hashed_pw, role="admin")
            db.session.add(new_admin)
            db.session.commit()
            print(f"Admin user created ({admin_username}/configured password).")
            
        # --- 启动时从数据库加载挂载持久化配置到内存 ---
        from database.models import SystemConfigEntry, CameraIntrinsic, VehicleClass, AlertRule

        default_entries = [
            ("model.conf", str(config.MODEL.CONF_THRESHOLD), "YOLO 置信度阈值"),
            ("model.active_model", config.MODEL.MODEL_PATH, "当前启用模型权重"),
            ("system.use_yolop", str(config.SYSTEM.USE_YOLOP), "是否开启 YOLOPv2 辅助检测"),
        ]
        for key, value, description in default_entries:
            entry = SystemConfigEntry.query.filter_by(setting_key=key).first()
            if not entry:
                db.session.add(SystemConfigEntry(
                    setting_key=key,
                    setting_value=value,
                    description=description,
                ))
        db.session.commit()
        
        # 加载所有 Key-Value 超参设置
        configs = SystemConfigEntry.query.all()
        for cfg in configs:
            if cfg.setting_key == "model.conf":
                setattr(config.MODEL, "CONF_THRESHOLD", float(cfg.setting_value))
            elif cfg.setting_key == "model.active_model":
                setattr(config.MODEL, "MODEL_PATH", cfg.setting_value)
            elif cfg.setting_key == "system.use_yolop":
                setattr(config.SYSTEM, "USE_YOLOP", cfg.setting_value.lower() == "true")
                
        # 加载全局激活的前摄相机标定数据 (假定 ID=1 是主相机)
        active_cam = db.session.get(CameraIntrinsic, 1)
        if active_cam:
            setattr(config.CAMERA, "FOCAL_LENGTH_X", active_cam.fx)
            setattr(config.CAMERA, "FOCAL_LENGTH_Y", active_cam.fy)
            setattr(config.CAMERA, "CENTER_X", active_cam.cx)
            setattr(config.CAMERA, "CENTER_Y", active_cam.cy)
            setattr(config.CAMERA, "CAMERA_HEIGHT", active_cam.camera_height)
        else:
            # 初始化一个留底
            default_cam = CameraIntrinsic(
                id=1, name="Front Camera", 
                fx=config.CAMERA.FOCAL_LENGTH_X, fy=config.CAMERA.FOCAL_LENGTH_Y,
                cx=config.CAMERA.CENTER_X, cy=config.CAMERA.CENTER_Y,
                camera_height=config.CAMERA.CAMERA_HEIGHT
            )
            db.session.add(default_cam)
            db.session.commit()
        
        # --- 播种车型物理参数表 (VehicleClass) ---
        existing_classes = VehicleClass.query.count()
        if existing_classes == 0:
            print("Seeding vehicle_classes table with default CLASS_HEIGHTS...")
            descriptions = {
                "car": "小型轿车", "van": "面包车/MPV", "truck": "卡车/货车",
                "bus": "公交/大巴", "pedestrian": "行人", "person": "行人",
                "cyclist": "骑行者", "tram": "有轨电车", "misc": "默认兜底"
            }
            for cls_name, height in config.CLASS_HEIGHTS.items():
                vc = VehicleClass(
                    class_name=cls_name, 
                    physical_height=height,
                    description=descriptions.get(cls_name, "")
                )
                db.session.add(vc)
            db.session.commit()
            print(f"  -> Seeded {len(config.CLASS_HEIGHTS)} vehicle classes.")
        else:
            # 从数据库加载到内存，覆盖 config.CLASS_HEIGHTS
            all_classes = VehicleClass.query.all()
            config.CLASS_HEIGHTS = {vc.class_name: vc.physical_height for vc in all_classes}
            print(f"Loaded {len(all_classes)} vehicle classes from DB.")
            
        # --- 播种报警规则表 (AlertRule) ---
        existing_rules = AlertRule.query.count()
        if existing_rules == 0:
            print("Seeding alert_rules table with defaults...")
            default_rules = [
                AlertRule(rule_name="ttc_threshold", rule_value=2.5, description="TTC 碰撞预警阈值（秒）", is_active=True),
                AlertRule(rule_name="warn_dist", rule_value=3.0, description="纵向绝对安全距离（米）", is_active=True),
            ]
            db.session.add_all(default_rules)
            db.session.commit()
            print("  -> Seeded 2 alert rules.")
        
        # 从 AlertRule 表加载到内存
        for rule in AlertRule.query.filter_by(is_active=True).all():
            if rule.rule_name == "ttc_threshold":
                setattr(config.SYSTEM, "TTC_THRESHOLD", rule.rule_value)
            elif rule.rule_name == "warn_dist":
                setattr(config.SYSTEM, "WARN_DIST", rule.rule_value)
            
    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
