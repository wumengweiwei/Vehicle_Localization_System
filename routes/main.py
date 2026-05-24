from flask import Blueprint, render_template, request, current_app, jsonify, redirect, url_for, send_from_directory, Response
from flask_login import login_required, current_user
import os
import cv2
import numpy as np
from pathlib import Path
from werkzeug.utils import secure_filename

from database.db import db
from database.models import DetectionLog
import config

main_bp = Blueprint('main', __name__)

# 全局单例 detector
detector = None

def get_detector():
    global detector
    import config
    
    if getattr(config.SYSTEM, 'USE_YOLOP', False):
        from core.yolop_detector import YOLOPDetector
        if not isinstance(detector, YOLOPDetector):
            detector = YOLOPDetector()
    else:
        from core.detector import ObjectDetector
        if not isinstance(detector, ObjectDetector):
            detector = ObjectDetector()
            
    return detector

@main_bp.route('/')
def index():
    return redirect(url_for('auth.login'))

# ================= 新版导航路由 =================

@main_bp.route('/overview')
@login_required
def overview():
    """1. 驾驶舱看板 (Dashboard) -> 系统总览"""
    # 真实数据源查询
    from datetime import datetime, date
    today = date.today()
    
    # 1. 统计今日检测总数与异常数
    today_logs = DetectionLog.query.filter(db.func.date(DetectionLog.timestamp) == today).all()
    total_inferences = len(today_logs)
    
    total_warnings = 0
    recent_warnings = []
    
    import json
    for log in today_logs:
        if not log.result_json: continue
        try:
            raw = json.loads(log.result_json)
            # 兼容新版 {"detections": [...], "fps": ...} 和老版 [...] 两种 payload
            info = raw.get("detections", []) if isinstance(raw, dict) else raw
            
            has_warning = any(item.get('is_warning', False) for item in info if isinstance(item, dict))
            if has_warning:
                total_warnings += 1
                recent_warnings.append(log)
        except:
            pass
            
    # 只取最近5条警报
    recent_warnings = sorted(recent_warnings, key=lambda x: x.timestamp, reverse=True)[:5]
    
    # 解析这5条预警的具体目标信息
    warning_details = []
    for log in recent_warnings:
        try:
            raw = json.loads(log.result_json)
            info = raw.get("detections", []) if isinstance(raw, dict) else raw
            for item in info:
                if not isinstance(item, dict): continue
                # 提取所有目标作为展示（前端可以依据 is_warning 高亮）
                warning_details.append({
                    'time': log.timestamp.strftime('%H:%M:%S.%f')[:-3],
                    'class': item.get('class_name', item.get('class', 'unknown')),
                    'conf': item.get('confidence', item.get('conf', 0.0)),
                    'x': item.get('x', item.get('x_offset', 0.0)),
                    'z': item.get('z', item.get('z_dist', 0.0)),
                    'is_warning': item.get('is_warning', False)
                })
        except: pass
        
    # 如果没数据就不展示或者仅展示一点
    # 提取最后一条记录计算最新参考 FPS
    last_fps = 0.0
    try:
        # 倒序遍历，取最新一条含 fps 的记录
        for log in reversed(today_logs):
            if log.result_json:
                jdata = json.loads(log.result_json)
                if isinstance(jdata, dict) and "fps" in jdata:
                    last_fps = jdata["fps"]
                    break
    except: pass
    
    return render_template(
        'dashboard_bigscreen.html', 
        user=current_user, 
        active_nav='overview',
        total_inferences=total_inferences,
        total_warnings=total_warnings,
        warning_details=warning_details,
        latest_fps=last_fps
    )

@main_bp.route('/dev/placeholder')
@login_required
def dev_placeholder():
    """用于新菜单的占位页面，提示功能开发中"""
    title = request.args.get('title', '功能开发中')
    return render_template('base.html', user=current_user, active_nav='placeholder',
                           custom_title=title, 
                           custom_content=f'<div class="tech-card" style="text-align:center; padding: 50px;"><i class="fa-solid fa-person-digging" style="font-size: 3rem; color: var(--warning); margin-bottom: 20px;"></i><h3>{title}</h3><p class="text-muted">此模块目前处于工程架构重构阶段，核心数据流尚未打通，敬请期待后续版本更新。</p></div>')

@main_bp.route('/api/dashboard_data')
@login_required
def api_dashboard_data():
    """Dashboard 轮询接口：返回实时统计数据 (JSON)"""
    from datetime import date
    import json, psutil
    
    today = date.today()
    today_logs = DetectionLog.query.filter(db.func.date(DetectionLog.timestamp) == today).all()
    total_inferences = len(today_logs)
    total_warnings = 0
    
    for log in today_logs:
        if not log.result_json: continue
        try:
            raw = json.loads(log.result_json)
            info = raw.get("detections", []) if isinstance(raw, dict) else raw
            if any(item.get('is_warning', False) for item in info if isinstance(item, dict)):
                total_warnings += 1
        except: pass
    
    # 取最新 FPS
    last_fps = 0.0
    for log in reversed(today_logs):
        if not log.result_json: continue
        try:
            jdata = json.loads(log.result_json)
            if isinstance(jdata, dict) and "fps" in jdata:
                last_fps = jdata["fps"]
                break
        except: pass
    
    # 系统资源
    import time
    cpu_percent = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    
    # 运行时间计算
    boot_time = psutil.boot_time()
    uptime_seconds = time.time() - boot_time
    hours, remainder = divmod(uptime_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    uptime_str = f"{int(hours)}小时{int(minutes)}分"
    
    # 车型识别占比分析
    class_counts = {"car": 0, "bus": 0, "truck": 0}
    total_objs = 0
    for log in today_logs[-100:]:  # 分析最近100条记录以提高性能并展示近期趋势
        if not log.result_json: continue
        try:
            raw = json.loads(log.result_json)
            info = raw.get("detections", []) if isinstance(raw, dict) else raw
            for item in info:
                if not isinstance(item, dict): continue
                c_name = str(item.get('class_name', item.get('class', 'car'))).lower()
                total_objs += 1
                if 'bus' in c_name: class_counts['bus'] += 1
                elif 'truck' in c_name: class_counts['truck'] += 1
                else: class_counts['car'] += 1
        except: pass

    if total_objs > 0:
        car_pct = min(100, int((class_counts['car'] / total_objs) * 100))
        bus_pct = min(100, int((class_counts['bus'] / total_objs) * 100))
        truck_pct = min(100, int((class_counts['truck'] / total_objs) * 100))
    else:
        car_pct, bus_pct, truck_pct = 0, 0, 0  # 无数据时不伪造比例
    
    return jsonify({
        "total_inferences": total_inferences,
        "total_warnings": total_warnings,
        "latest_fps": last_fps,
        "cpu_percent": cpu_percent,
        "mem_percent": mem.percent,
        "disk_percent": disk.percent,
        "uptime": uptime_str,
        "car_pct": car_pct,
        "bus_pct": bus_pct,
        "truck_pct": truck_pct
    })

@main_bp.route('/localization/image')
@login_required
def loc_image():
    """2. 实时感知与定位 -> 静态图像定位"""
    return render_template('loc_image.html', user=current_user, active_nav='loc_image')

@main_bp.route('/localization/batch_image')
@login_required
def loc_batch_image():
    """2. 实时感知与定位 -> 批量图像定位"""
    return render_template('loc_batch_image.html', user=current_user, active_nav='loc_batch_image')

@main_bp.route('/localization/video')
@login_required
def loc_video():
    """2. 实时感知与定位 -> 视频流实况"""
    return render_template('loc_video.html', user=current_user, active_nav='loc_video')

@main_bp.route('/localization/camera')
@login_required
def loc_camera():
    """2. 实时感知与定位 -> 实时摄像头"""
    return render_template('loc_camera.html', user=current_user, active_nav='loc_camera')

@main_bp.route('/history/search')
@login_required
def history_search():
    """3. 历史数据与分析 -> 定位数据查询 (HTML 页面)"""
    return render_template('history_search.html', user=current_user, active_nav='history_search')

@main_bp.route('/api/history')
@login_required
def api_history():
    """获取历史数据记录 (JSON API)"""
    page = request.args.get('page', 1, type=int)
    start_date = request.args.get('start_date', type=str)
    end_date = request.args.get('end_date', type=str)
    filter_class = request.args.get('filter_class', type=str)
    
    per_page = 10
    query = DetectionLog.query.filter(DetectionLog.result_json != None)
    
    if start_date:
        try:
            from datetime import datetime
            sd = datetime.strptime(start_date, '%Y-%m-%d')
            query = query.filter(DetectionLog.timestamp >= sd)
        except: pass
        
    if end_date:
        try:
            from datetime import datetime, timedelta
            ed = datetime.strptime(end_date, '%Y-%m-%d') + timedelta(days=1)
            query = query.filter(DetectionLog.timestamp < ed)
        except: pass
        
    if filter_class and filter_class != 'all':
        query = query.filter(DetectionLog.result_json.like(f'%{filter_class}%'))
    
    # 获取所有的含有结果的历史日志（降序）
    pagination = query.order_by(DetectionLog.timestamp.desc()).paginate(page=page, per_page=per_page, error_out=False)
    
    items = []
    import json
    for log in pagination.items:
        try:
            info = json.loads(log.result_json)
            
            # 兼容带有 fps 字段的新版本 payload 和老版本列表 payload
            target_list = info.get("detections", []) if isinstance(info, dict) else info
            
            # 为了平铺展示，如果一张图里检测出多个目标，我们展开展示或者仅展示最危险的一个。
            # 这里采取展开平铺的策略，但是对前端分页可能带来条数误差，所以采取“提取一张图中所有检测目标的汇总缩略”或展开
            for idx, obj in enumerate(target_list):
                if not isinstance(obj, dict): continue
                items.append({
                    "id": f"#{log.id}-{idx}",
                    "timestamp": log.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    "media": log.media_path or "未知源",
                    "class": obj.get('class_name', obj.get('class', 'unknown')).upper(),
                    "conf": f"{obj.get('confidence', obj.get('conf', 0.0)):.2f}",
                    "z": f"{obj.get('z', obj.get('z_dist', 0.0)):.2f}",
                    "x": f"{obj.get('x', obj.get('x_offset', 0.0)):.2f}",
                    "is_warning": obj.get('is_warning', False)
                })
        except: pass
        
    return jsonify({
        "items": items,
        "total": pagination.total,
        "pages": pagination.pages,
        "current_page": page
    })

@main_bp.route('/history/stats')
@login_required
def history_stats():
    """4. 历史数据与分析 -> 统计可视化 (HTML页面) """
    return render_template('history_stats.html', user=current_user, active_nav='history_stats')

@main_bp.route('/api/stats')
@login_required
def api_stats():
    """获取所有统计和绘图所需的数据 (JSON API)"""
    from collections import Counter
    from datetime import datetime
    logs = DetectionLog.query.filter(DetectionLog.result_json != None).all()
    
    class_counts = Counter()
    scatter_data = []
    
    from datetime import timedelta
    today = datetime.now().date()
    days = [(today - timedelta(days=i)).strftime('%m-%d') for i in range(6, -1, -1)]
    line_counts = {day: 0 for day in days}
    
    import json
    for log in logs:
        try:
            info = json.loads(log.result_json)
            target_list = info.get("detections", []) if isinstance(info, dict) else info
            
            day_str = log.timestamp.strftime('%m-%d')
            if day_str in line_counts:
                line_counts[day_str] += len(target_list)
                
            for item in target_list:
                cls_name = item.get('class_name', item.get('class', 'unknown')).upper()
                class_counts[cls_name] += 1
                
                x = item.get('x', item.get('x_offset', 0.0))
                z = item.get('z', item.get('z_dist', 0.0))
                scatter_data.append([x, z, cls_name])
        except: pass

    # 防卡死：根据 limit 进行散点抽样
    limit = request.args.get('limit', 1000, type=int)
    if limit > 0 and len(scatter_data) > limit:
        import random
        scatter_data = random.sample(scatter_data, limit)

    pie_data = [{"value": v, "name": k} for k, v in class_counts.items()]
    if not pie_data:
        pie_data = [{"value": 0, "name": "暂无数据"}]
        
    line_series = [line_counts[d] for d in days]
        
    return jsonify({
        "pie_data": pie_data,
        "scatter_data": scatter_data,
        "line_data": {
            "xAxis": days,
            "series": line_series
        }
    })

@main_bp.route('/config/camera')
@login_required
def config_camera():
    """5. 参数配置与管理 -> 相机标定参数 (HTML页面)"""
    return render_template('config_camera.html', user=current_user, active_nav='config_camera')

@main_bp.route('/config/model')
@login_required
def config_model():
    """6. 参数配置与管理 -> YOLO模型设置 (HTML页面)"""
    return render_template('config_model.html', user=current_user, active_nav='config_model')

import config

@main_bp.route('/api/config_info')
@login_required
def api_config_info():
    """返回当前的参数配置内容"""
    return jsonify({
        "camera": {
            "fx": getattr(config.CAMERA, "FOCAL_LENGTH_X", 1200.0),
            "fy": getattr(config.CAMERA, "FOCAL_LENGTH_Y", 1200.0),
            "cx": getattr(config.CAMERA, "CENTER_X", 640.0),
            "cy": getattr(config.CAMERA, "CENTER_Y", 360.0),
            "h": getattr(config.CAMERA, "CAMERA_HEIGHT", 1.5)
        },
        "model": {
            "conf": getattr(config.MODEL, "CONF_THRESHOLD", 0.45),
            "active_model": getattr(config.MODEL, "MODEL_PATH", "weights/YOLOv26best.pt"),
            "use_yolop": getattr(config.SYSTEM, "USE_YOLOP", False)
        }
    })

@main_bp.route('/api/update_camera', methods=['POST'])
@login_required
def api_update_camera():
    """接收并写入新的相机配置到内存 config 中，并同步入库（在不刷新前持续生效）"""
    data = request.json
    try:
        from database.models import CameraIntrinsic
        fx, fy = float(data.get('fx', 1200.0)), float(data.get('fy', 1200.0))
        cx, cy = float(data.get('cx', 640.0)), float(data.get('cy', 360.0))
        h = float(data.get('h', 1.5))
        
        # 1. 更新内存设定
        object.__setattr__(config.CAMERA, "FOCAL_LENGTH_X", fx)
        object.__setattr__(config.CAMERA, "FOCAL_LENGTH_Y", fy)
        object.__setattr__(config.CAMERA, "CENTER_X", cx)
        object.__setattr__(config.CAMERA, "CENTER_Y", cy)
        object.__setattr__(config.CAMERA, "CAMERA_HEIGHT", h)
        
        # 2. 通知 global detector 热更新 estimator
        global detector
        if detector and hasattr(detector, 'estimator') and detector.estimator:
            detector.estimator.fx = fx
            detector.estimator.fy = fy
            detector.estimator.cx = cx
            detector.estimator.cy = cy
            detector.estimator.camera_height = h
            
        # 3. 落库持久化
        from database.db import db
        cam = db.session.get(CameraIntrinsic, 1)
        if not cam:
            cam = CameraIntrinsic(id=1, name="Front Camera")
            db.session.add(cam)
        cam.fx = fx
        cam.fy = fy
        cam.cx = cx
        cam.cy = cy
        cam.camera_height = h
        db.session.commit()
            
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@main_bp.route('/api/update_model_conf', methods=['POST'])
@login_required
def api_update_model_conf():
    """接收并写入置信度阈值"""
    data = request.json
    try:
        val = float(data.get('conf', 0.45))
        # 1. 更新内存
        object.__setattr__(config.MODEL, "CONF_THRESHOLD", val)
        
        # 2. 落库持久化
        from database.models import SystemConfigEntry
        from database.db import db
        entry = SystemConfigEntry.query.filter_by(setting_key="model.conf").first()
        if not entry:
            entry = SystemConfigEntry(setting_key="model.conf", description="YOLO 置信度阈值")
            db.session.add(entry)
        entry.setting_value = str(val)
        db.session.commit()
        
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@main_bp.route('/api/toggle_yolop', methods=['POST'])
@login_required
def api_toggle_yolop():
    """开关 YOLOPv2 全景语义分割附加功能"""
    data = request.json
    try:
        use_yolop = bool(data.get('use_yolop', False))
        
        # 1. 更新内存配置
        object.__setattr__(config.SYSTEM, "USE_YOLOP", use_yolop)
        
        # 2. 清除 global detector，使下一次推理时重新实例化
        global detector
        detector = None 
        
        # 3. 持久化到数据库
        from database.models import SystemConfigEntry
        from database.db import db
        entry = SystemConfigEntry.query.filter_by(setting_key="system.use_yolop").first()
        if not entry:
            entry = SystemConfigEntry(setting_key="system.use_yolop", description="是否开启 YOLOPv2 辅助检测")
            db.session.add(entry)
        entry.setting_value = str(use_yolop)
        db.session.commit()
        
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

# ================= 兼容旧版路由 (临时重定向防止报错) =================
@main_bp.route('/dashboard')
@login_required
def dashboard():
    return redirect(url_for('main.overview'))

# --- 模型管理 API ---
@main_bp.route('/api/models', methods=['GET'])
@login_required
def list_models():
    """列出 weights 目录下的所有 .pt 模型"""
    # 优先查找 config 定义的路径
    if hasattr(config.MODEL, "model_path_abs"):
        weights_dir = Path(config.MODEL.model_path_abs).parent
    else:
        # Fallback
        weights_dir = Path(current_app.root_path).parent / 'weights'
    
    if not weights_dir.exists():
         # 尝试相对于 app.py 的路径
         weights_dir = Path(current_app.root_path) / 'weights'
    
    if not weights_dir.exists():
        return jsonify([])
        
    models = [f.name for f in weights_dir.glob("*.pt")]
    return jsonify(models)

@main_bp.route('/api/switch_model', methods=['POST'])
@login_required
def switch_model():
    """切换模型"""
    data = request.get_json()
    model_name = data.get('model_name')
    if not model_name:
        return jsonify({'error': 'No model name provided'}), 400
        
    det = get_detector()
    
    # 查找模型路径
    if hasattr(config.MODEL, "model_path_abs"):
        base_dir = Path(config.MODEL.model_path_abs).parent
    else:
        base_dir = Path(current_app.root_path).parent / 'weights'
        
    model_path = base_dir / model_name
    
    if not model_path.exists():
         # Try local weights dir
         base_dir = Path(current_app.root_path) / 'weights'
         model_path = base_dir / model_name
    
    if not model_path.exists():
         return jsonify({'error': f'Model file not found: {model_name}'}), 404
         
    success = det.load_model(str(model_path))
    if success:
        # 落库持久化当前选用模型
        try:
            from database.models import SystemConfigEntry
            from database.db import db
            entry = SystemConfigEntry.query.filter_by(setting_key="model.active_model").first()
            if not entry:
                entry = SystemConfigEntry(setting_key="model.active_model", description="当前激活的推断权重")
                db.session.add(entry)
            entry.setting_value = f"weights/{model_name}"
            db.session.commit()
            
            # 同步更新 config
            object.__setattr__(config.MODEL, "MODEL_PATH", f"weights/{model_name}")
            object.__setattr__(config.MODEL, "model_path_abs", str(model_path))
        except Exception as e:
            print(f"Failed to persist model switch to DB: {e}")
            
        return jsonify({'message': f'Switched to {model_name}'})
    else:
        return jsonify({'error': 'Failed to load model'}), 500

# --- 图片上传 (Stateless) ---
@main_bp.route('/upload', methods=['POST'])
@login_required
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    filename = secure_filename(file.filename)
    
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        # 1. 读取文件到内存
        file_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if frame is None:
             return jsonify({'error': 'Failed to decode image'}), 400

        # 2. 调用检测器 (process_frame 现在返回拼接后的 Frame + BEV)
        det = get_detector()
        annotated, info, fps = det.process_frame(frame)
        
        # 3. 编码结果
        success, encoded_img = cv2.imencode('.jpg', annotated)
        if not success:
            return jsonify({'error': 'Failed to encode result'}), 500
            
        import base64
        import json
        b64_string = base64.b64encode(encoded_img).decode('utf-8')
        
        # 4. 写入数据库记录
        try:
            db_payload = {
                "detections": info,
                "fps": round(fps, 1)
            }
            log_entry = DetectionLog(
                media_path=filename,
                media_type="image",
                result_json=json.dumps(db_payload, ensure_ascii=False),
                user_id=current_user.id if current_user.is_authenticated else None
            )
            db.session.add(log_entry)
            db.session.commit()
        except Exception as e:
            print(f"Error saving to DB: {e}")
            db.session.rollback()
        
        return jsonify({
            'message': 'Processed successfully', 
            'result_image_b64': b64_string,
            'detections': info
        })
    
    return jsonify({'message': 'Video upload handled by /upload_video_feed'}), 400

# --- 视频流与监控 ---

def generate_frames(app_for_db, video_path):
    import cv2
    import os
    if not os.path.exists(video_path):
        return
        
    # 在生成器中自行掌控生命周期，避免全局竞态或死锁
    video_source = cv2.VideoCapture(video_path)
    if not video_source.isOpened():
        return

    # 读取视频源的原始帧率，用于控速以原速播放
    src_fps = video_source.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 30.0  # 兜底默认值
    frame_interval = 1.0 / src_fps  # 每帧应持续的秒数

    det = get_detector()
    import time
    from database.db import db
    from database.models import DetectionLog
    import json
    
    last_log_time = 0
    LOG_INTERVAL = 5.0  # 每 5 秒无条件存一次日志，避免 IO 拖慢推理
    WARN_COOLDOWN = 1.0 # 报警存入的冷却时间 1 秒

    try:
        while True:
            frame_start = time.time()
            
            success, frame = video_source.read()
            if not success:
                break
                
            # 处理帧 (包含 BEV 拼接)
            annotated, info, fps = det.process_frame(frame)
            
            # --- 策略性数据持久化落库 ---
            current_time = time.time()
            has_warning = any(obj.get('is_warning', False) for obj in info)
            
            # 触发条件：有警告且经过1秒冷却；或者虽然安全但是距离上次记录已经过了3秒
            should_log = (has_warning and (current_time - last_log_time >= WARN_COOLDOWN)) or \
                         (current_time - last_log_time >= LOG_INTERVAL)
                         
            if should_log and info:
                last_log_time = current_time
                # 使用传入的有效 context 保证 DB 写入
                with app_for_db.app_context():
                    try:
                        db_payload = {
                            "detections": info,
                            "fps": round(fps, 1)
                        }
                        new_log = DetectionLog(
                            media_path="video_stream",
                            media_type="video",
                            result_json=json.dumps(db_payload, ensure_ascii=False),
                            user_id=current_user.id if hasattr(current_user, 'id') else 1,
                            camera_id=1
                        )
                        db.session.add(new_log)
                        db.session.commit()
                    except Exception as e:
                        print(f"Error logging video frame: {e}")
            
            # 编码为 JPEG（降低质量以加快编码速度与减少传输数据量）
            ret, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # 按视频源原始帧率控速，避免 GPU 太快导致"快放"效果
            elapsed = time.time() - frame_start
            wait = frame_interval - elapsed
            if wait > 0:
                time.sleep(wait)
    finally:
        # 当客户端断开、流读取完毕或产生异常时，确保底层 C++ 解码器被清理
        if video_source is not None:
            video_source.release()

@main_bp.route('/upload_video', methods=['POST'])
@login_required
def upload_video():
    """接收视频文件，记录临时文件并返回播放 URL"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    # 保存临时文件
    temp_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, 'temp_video.mp4')
    
    # 覆盖式写入（若有多用户并发会冲突，但作为单用户演示足够）
    file.save(temp_path)
    
    return jsonify({'video_feed_url': url_for('main.video_feed')})

@main_bp.route('/video_feed')
def video_feed():
    app = current_app._get_current_object()
    temp_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'temp')
    temp_path = os.path.join(temp_dir, 'temp_video.mp4')
    
    return Response(generate_frames(app, temp_path), mimetype='multipart/x-mixed-replace; boundary=frame')

@main_bp.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(current_app.config['UPLOAD_FOLDER'], filename)

# --- 实时摄像头推流 ---
_camera_source = None  # 摄像头源句柄（IP URL 或设备号）
_camera_running = False
_toy_height = 0.15 # 独立暂存车高

# 答辩演示专用：摄像头模式固定使用玩具车模型
_TOY_CAR_MODEL = "toy_car.pt"

def generate_camera_frames(app_for_db, source):
    """从摄像头源读取帧并实时推理（答辩演示模式：使用 toy_car.pt）"""
    import cv2, time, json
    global _camera_running, detector
    from database.db import db
    from database.models import DetectionLog
    
    # 尝试将 source 转为整数（USB 设备号）
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass  # 保持为 URL 字符串
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return
    
    _camera_running = True

    # ---- 答辩演示：进入摄像头模式前的环境与状态接管 ----
    original_model_path = getattr(config.MODEL, 'model_path_abs', None)
    original_use_yolop = getattr(config.SYSTEM, 'USE_YOLOP', False)
    original_car_height = config.CLASS_HEIGHTS.get('car', 1.5)
    
    try:
        # 1. 强制关闭 YOLOPv2 (因不必要的性能消耗叠加)
        if original_use_yolop:
            object.__setattr__(config.SYSTEM, "USE_YOLOP", False)
            detector = None  # 触发销毁当前 YOLOPDetector
            
        det = get_detector() # 拿到的必定是原版 ObjectDetector
        det.camera_mode = True  # 标记摄像头模式，BEV 将缩小显示
        
        # 2. 加载专用玩具车模型
        from pathlib import Path
        weights_dir = Path(app_for_db.root_path) / 'weights'
        toy_model_path = weights_dir / _TOY_CAR_MODEL
        if not toy_model_path.exists():
            toy_model_path = Path(app_for_db.root_path).parent / 'weights' / _TOY_CAR_MODEL
            
        if toy_model_path.exists():
            det.load_model(str(toy_model_path))
            print(f"[摄像头响应] 已隔离环境并切换至: {toy_model_path}")
        else:
            print(f"[摄像头响应] 未找到 {_TOY_CAR_MODEL}，降级使用当前模型。")
            
        # 3. 拦截覆写目标标定高度（适配局域微缩场景，将所有 car 当做 toy_car 测距）
        config.CLASS_HEIGHTS['car'] = _toy_height
        config.CLASS_HEIGHTS['toy_car'] = _toy_height
        print(f"[摄像头响应] 测距物理高度阈值已复写: {_toy_height} m")
        
    except Exception as e:
        print(f"[摄像头模式] 环境隔离时发生异常: {e}")
    # ------------------------------------------------
    
    last_log_time = 0
    LOG_INTERVAL = 5.0
    WARN_COOLDOWN = 1.0
    
    try:
        while _camera_running:
            success, frame = cap.read()
            if not success:
                # 摄像头可能临时断开，等待一下再重试
                time.sleep(0.1)
                continue
                
            annotated, info, fps = det.process_frame(frame)
            
            # 策略性落库
            current_time = time.time()
            has_warning = any(obj.get('is_warning', False) for obj in info)
            should_log = (has_warning and (current_time - last_log_time >= WARN_COOLDOWN)) or \
                         (current_time - last_log_time >= LOG_INTERVAL)
            
            if should_log and info:
                last_log_time = current_time
                with app_for_db.app_context():
                    try:
                        db_payload = { "detections": info, "fps": round(fps, 1) }
                        new_log = DetectionLog(
                            media_path="camera_live",
                            media_type="camera",
                            result_json=json.dumps(db_payload, ensure_ascii=False),
                            user_id=1,
                            camera_id=1
                        )
                        db.session.add(new_log)
                        db.session.commit()
                    except Exception as e:
                        print(f"Error logging camera stream: {e}")
            
            ret, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        _camera_running = False
        print(f"[摄像头响应] Generator 退出。_camera_running={_camera_running}, 开始执行 finally 清理环境...")
        if cap is not None:
            cap.release()
            
        # ---- 摄像头关闭后：安全无损还原原始环境状态 ----
        try:
            print(f"[摄像头响应] 正在还原环境。原本系统开启了 YOLOP: {original_use_yolop}")
            # 1. 还原物理参数
            config.CLASS_HEIGHTS['car'] = original_car_height
            
            # 2. 还原 YOLOP 引擎状态及权重
            if original_use_yolop:
                object.__setattr__(config.SYSTEM, "USE_YOLOP", True)
                detector = None # 触发下次构建 YOLOPDetector
                print("[摄像头响应] 已经销毁临时单模 ObjectDetector，预约重构 YOLOPDetector")
            else:
                if original_model_path:
                    det = get_detector()
                    det.load_model(str(original_model_path))
                    print(f"[摄像头响应] 已直接载入原单模权重 {original_model_path}")
            print("[摄像头响应] 原始状态恢复完毕。")
            # 恢复 BEV 尺寸
            det = get_detector()
            if hasattr(det, 'camera_mode'):
                det.camera_mode = False
        except Exception as e:
            print(f"[摄像头模式] 恢复原始模型时出错: {e}")

@main_bp.route('/camera_feed')
def camera_feed():
    """实时读取全局 _camera_source 处理好的 MJPEG 流"""
    global _camera_source, _camera_running
    if not _camera_source:
        return jsonify({"error": "No camera selected"}), 400
    
    app = current_app._get_current_object()
    return Response(generate_camera_frames(app, _camera_source), mimetype='multipart/x-mixed-replace; boundary=frame')

@main_bp.route('/api/start_camera', methods=['POST'])
@login_required
def start_camera():
    global _camera_source, _camera_running, _toy_height
    data = request.json
    source = data.get('source')
    toy_height = data.get('toy_height', 0.15)
    
    if source is None:
        return jsonify({"success": False, "error": "Missing source"})
        
    _camera_source = source
    
    try:
        _toy_height = float(toy_height)
    except:
        _toy_height = 0.15
        
    _camera_running = False # 强制旧生成器退出
    
    import time
    time.sleep(0.5) 
    
    return jsonify({"success": True, "stream_url": url_for("main.camera_feed")})

@main_bp.route('/api/stop_camera', methods=['POST'])
@login_required
def stop_camera():
    global _camera_running, _camera_source
    _camera_running = False
    _camera_source = None
    return jsonify({"success": True})

# --- 报警规则与设备日志 ---
@main_bp.route('/config/alert')
@login_required
def config_alert():
    """7. 参数配置与管理 -> 报警规则"""
    return render_template('config_alert.html', user=current_user, active_nav='config_alert')

# --- 报警数据导出 ---
@main_bp.route('/alert/export')
@login_required
def alert_export():
    """报警数据导出页面"""
    return render_template('alert_export.html', user=current_user, active_nav='alert_export')

@main_bp.route('/api/alert_export_data')
@login_required
def api_alert_export_data():
    """报警导出 - 数据预览接口 (JSON)"""
    import json
    from datetime import datetime, timedelta

    page = request.args.get('page', 1, type=int)
    start_date = request.args.get('start_date', type=str)
    end_date = request.args.get('end_date', type=str)
    alert_type = request.args.get('alert_type', 'all', type=str)
    filter_class = request.args.get('filter_class', 'all', type=str)
    per_page = 20

    query = DetectionLog.query.filter(DetectionLog.result_json != None)

    if start_date:
        try:
            sd = datetime.strptime(start_date, '%Y-%m-%d')
            query = query.filter(DetectionLog.timestamp >= sd)
        except: pass

    if end_date:
        try:
            ed = datetime.strptime(end_date, '%Y-%m-%d') + timedelta(days=1)
            query = query.filter(DetectionLog.timestamp < ed)
        except: pass

    if filter_class and filter_class != 'all':
        query = query.filter(DetectionLog.result_json.like(f'%{filter_class}%'))

    # 先获取所有匹配的日志用于统计
    all_logs = query.order_by(DetectionLog.timestamp.desc()).all()

    # 展开为逐目标记录
    all_items = []
    total_warnings = 0
    total_safe = 0

    for log in all_logs:
        try:
            info = json.loads(log.result_json)
            target_list = info.get("detections", []) if isinstance(info, dict) else info

            for idx, obj in enumerate(target_list):
                if not isinstance(obj, dict): continue

                is_warning = obj.get('is_warning', False)
                cls_name = obj.get('class_name', obj.get('class', 'unknown')).lower()

                # 类别过滤
                if filter_class and filter_class != 'all':
                    if filter_class not in cls_name:
                        continue

                # 报警类型过滤
                if alert_type == 'warning' and not is_warning:
                    continue
                if alert_type == 'safe' and is_warning:
                    continue

                if is_warning:
                    total_warnings += 1
                else:
                    total_safe += 1

                all_items.append({
                    "timestamp": log.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    "media": log.media_path or "未知源",
                    "class": cls_name.upper(),
                    "conf": f"{obj.get('confidence', obj.get('conf', 0.0)):.2f}",
                    "z": f"{obj.get('z', obj.get('z_dist', 0.0)):.2f}",
                    "x": f"{obj.get('x', obj.get('x_offset', 0.0)):.2f}",
                    "is_warning": is_warning
                })
        except: pass

    total_count = len(all_items)
    total_pages = max(1, (total_count + per_page - 1) // per_page)
    page = max(1, min(page, total_pages))

    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    page_items = all_items[start_idx:end_idx]

    return jsonify({
        "items": page_items,
        "stats": {
            "total": total_count,
            "warnings": total_warnings,
            "safe": total_safe
        },
        "pages": total_pages,
        "current_page": page
    })

@main_bp.route('/api/alert_export_csv')
@login_required
def api_alert_export_csv():
    """报警导出 - CSV 文件下载"""
    import json, io, csv
    from datetime import datetime, timedelta

    start_date = request.args.get('start_date', type=str)
    end_date = request.args.get('end_date', type=str)
    alert_type = request.args.get('alert_type', 'all', type=str)
    filter_class = request.args.get('filter_class', 'all', type=str)

    query = DetectionLog.query.filter(DetectionLog.result_json != None)

    if start_date:
        try:
            sd = datetime.strptime(start_date, '%Y-%m-%d')
            query = query.filter(DetectionLog.timestamp >= sd)
        except: pass

    if end_date:
        try:
            ed = datetime.strptime(end_date, '%Y-%m-%d') + timedelta(days=1)
            query = query.filter(DetectionLog.timestamp < ed)
        except: pass

    if filter_class and filter_class != 'all':
        query = query.filter(DetectionLog.result_json.like(f'%{filter_class}%'))

    logs = query.order_by(DetectionLog.timestamp.desc()).limit(10000).all()

    # 构建 CSV
    output = io.StringIO()
    output.write('\ufeff')  # UTF-8 BOM for Excel
    writer = csv.writer(output)
    writer.writerow(['序号', '时间戳', '数据来源', '目标类别', '置信度', '纵向距离Z(m)', '横向距离X(m)', '报警状态'])

    row_idx = 0
    for log in logs:
        try:
            info = json.loads(log.result_json)
            target_list = info.get("detections", []) if isinstance(info, dict) else info

            for obj in target_list:
                if not isinstance(obj, dict): continue

                is_warning = obj.get('is_warning', False)
                cls_name = obj.get('class_name', obj.get('class', 'unknown')).lower()

                if filter_class and filter_class != 'all':
                    if filter_class not in cls_name:
                        continue
                if alert_type == 'warning' and not is_warning:
                    continue
                if alert_type == 'safe' and is_warning:
                    continue

                row_idx += 1
                writer.writerow([
                    row_idx,
                    log.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                    log.media_path or '未知源',
                    cls_name.upper(),
                    f"{obj.get('confidence', obj.get('conf', 0.0)):.2f}",
                    f"{obj.get('z', obj.get('z_dist', 0.0)):.2f}",
                    f"{obj.get('x', obj.get('x_offset', 0.0)):.2f}",
                    '危险警告' if is_warning else '安全'
                ])
        except: pass

    # 生成文件名
    fn_start = start_date or 'all'
    fn_end = end_date or 'all'
    filename = f"alert_export_{fn_start}_{fn_end}.csv"

    csv_content = output.getvalue()
    output.close()

    return Response(
        csv_content,
        mimetype='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename={filename}'}
    )

@main_bp.route('/system/device_logs')
@login_required
def device_logs():
    """8. 系统设置 -> 设备与日志"""
    return render_template('system_logs.html', user=current_user, active_nav='device_logs')

@main_bp.route('/api/alert_info')
@login_required
def api_alert_info():
    from database.models import AlertRule
    rules = AlertRule.query.filter_by(is_active=True).all()
    ttc = 2.5
    z_dist = 3.0
    for rule in rules:
        if rule.rule_name == "ttc_threshold":
            ttc = rule.rule_value
        elif rule.rule_name == "warn_dist":
            z_dist = rule.rule_value
    return jsonify({"alert": {"ttc": ttc, "z_dist": z_dist}})

@main_bp.route('/api/update_alert_rules', methods=['POST'])
@login_required
def api_update_alert_rules():
    data = request.json
    try:
        ttc = float(data.get('ttc', 2.5))
        z_dist = float(data.get('z_dist', 3.0))
        
        # 1. 更新内存
        object.__setattr__(config.SYSTEM, "TTC_THRESHOLD", ttc)
        object.__setattr__(config.SYSTEM, "WARN_DIST", z_dist)
        
        # 2. 写入 AlertRule 专用表
        from database.models import AlertRule
        from database.db import db
        
        rule_ttc = AlertRule.query.filter_by(rule_name="ttc_threshold").first()
        if not rule_ttc:
            rule_ttc = AlertRule(rule_name="ttc_threshold", description="TTC 碰撞预警阈值（秒）", is_active=True)
            db.session.add(rule_ttc)
        rule_ttc.rule_value = ttc

        rule_dist = AlertRule.query.filter_by(rule_name="warn_dist").first()
        if not rule_dist:
            rule_dist = AlertRule(rule_name="warn_dist", description="纵向绝对安全距离（米）", is_active=True)
            db.session.add(rule_dist)
        rule_dist.rule_value = z_dist
        
        db.session.commit()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@main_bp.route('/api/system_logs_data')
@login_required
def api_system_logs_data():
    import psutil, time, json
    cpu_percent = psutil.cpu_percent(interval=0)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    uptime_seconds = time.time() - psutil.boot_time()
    hours, remainder = divmod(uptime_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    uptime_str = f"{int(hours)}小时{int(minutes)}分"
    
    logs = DetectionLog.query.order_by(DetectionLog.timestamp.desc()).limit(20).all()
    out_logs = []
    
    for l in reversed(logs):
        if not l.result_json: continue
        try:
            info = json.loads(l.result_json)
            dets = info.get("detections", []) if isinstance(info, dict) else info
            fps = info.get("fps", 0) if isinstance(info, dict) else 0
            count = len([x for x in dets if isinstance(x, dict)])
            has_warn = any(x.get('is_warning', False) for x in dets if isinstance(x, dict))
            time_str = l.timestamp.strftime('[%H:%M:%S]')
            media = l.media_path or "Unknown"
            if len(media) > 15: media = media[-15:]
            out_logs.append({
                "id": l.id,
                "time": time_str,
                "media": media,
                "count": count,
                "fps": fps,
                "has_warning": has_warn
            })
        except: pass
        
    return jsonify({
        "sys": {"cpu_percent": cpu_percent, "mem_percent": mem.percent, "disk_percent": disk.percent, "uptime": uptime_str},
        "logs": out_logs
    })

# --- 车型物理参数管理 API ---
@main_bp.route('/api/vehicle_classes', methods=['GET'])
@login_required
def api_vehicle_classes():
    """获取所有车型物理高度配置"""
    from database.models import VehicleClass
    classes = VehicleClass.query.order_by(VehicleClass.class_name).all()
    return jsonify([{
        "id": vc.id,
        "class_name": vc.class_name,
        "physical_height": vc.physical_height,
        "description": vc.description or ""
    } for vc in classes])

@main_bp.route('/api/vehicle_classes', methods=['POST'])
@login_required
def api_update_vehicle_class():
    """更新车型物理高度（同步写入数据库和内存）"""
    data = request.json
    try:
        class_name = data.get('class_name', '').strip().lower()
        height = float(data.get('physical_height', 1.5))
        
        if not class_name:
            return jsonify({"success": False, "error": "class_name 不能为空"}), 400
        
        from database.models import VehicleClass
        from database.db import db
        
        vc = VehicleClass.query.filter_by(class_name=class_name).first()
        if not vc:
            # 新增
            vc = VehicleClass(class_name=class_name, physical_height=height, description=data.get('description', ''))
            db.session.add(vc)
        else:
            # 更新
            vc.physical_height = height
            if 'description' in data:
                vc.description = data['description']
        
        db.session.commit()
        
        # 同步到内存
        config.CLASS_HEIGHTS[class_name] = height
        
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400
