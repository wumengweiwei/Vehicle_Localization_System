"""目标检测与三维信息估计（YOLO + 单目测距）。

该模块负责：
1) 加载 Ultralytics YOLO 模型；
2) 对输入视频帧进行目标检测；
3) 将检测框转换为 (x_center, y_center, w, h) 并调用 DistanceEstimator 估计三维信息：
   - z：纵向距离/深度（米）
   - x：横向距离（米，右正左负）
   - azimuth：方位角（度）
4) 将结果绘制到画面上，并输出结构化 detection_info。

健壮性：
- 没检测到目标：返回原图和空列表；
- 单个检测框测距失败：跳过该框，不影响其它结果。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

import config
from core.estimator import DistanceEstimator
from core.visualizer import BEVDrawer
from ultralytics import YOLO

def box_iou(box1, box2):
    """计算两个边界框(cx, cy, w, h)的交并比(IoU)"""
    b1_x1, b1_y1 = box1[0] - box1[2] / 2, box1[1] - box1[3] / 2
    b1_x2, b1_y2 = box1[0] + box1[2] / 2, box1[1] + box1[3] / 2
    b2_x1, b2_y1 = box2[0] - box2[2] / 2, box2[1] - box2[3] / 2
    b2_x2, b2_y2 = box2[0] + box2[2] / 2, box2[1] + box2[3] / 2
    
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)
    
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    
    return inter_area / (b1_area + b2_area - inter_area + 1e-6)

class SimpleTracker:
    """简单的基于 IoU 的目标追踪和 EMA 滤波器"""
    def __init__(self, ema_alpha=0.3):
        self.tracks = {}  # dict {id: {'bbox': (cx, cy, w, h), 'z': z, 'x': x, 'vx': 0, 'vz': 0, 'missed': 0}}
        self.next_id = 1
        self.ema_alpha = ema_alpha
        
    def update(self, current_detections, dt):
        """
        current_detections: list of dict {'bbox': (cx, cy, w, h), 'z_raw': z, 'x_raw': x, ...}
        返回更新后的追踪结果，带有 assigned_id, smoothed_z, 等等
        """
        from scipy.optimize import linear_sum_assignment
        
        if not self.tracks:
            # 首次初始化
            for det in current_detections:
                det['track_id'] = self.next_id
                det['z'] = det['z_raw']
                det['x'] = det['x_raw']
                det['vz'] = 0.0 # m/s
                self.tracks[self.next_id] = {'bbox': det['bbox'], 'z': det['z'], 'x': det['x'], 'missed': 0}
                self.next_id += 1
            return current_detections
            
        # 计算 cost matrix (1 - IoU)
        track_ids = list(self.tracks.keys())
        cost_matrix = np.ones((len(current_detections), len(track_ids)))
        
        for i, det in enumerate(current_detections):
            for j, tid in enumerate(track_ids):
                iou = box_iou(det['bbox'], self.tracks[tid]['bbox'])
                cost_matrix[i, j] = 1.0 - iou
                
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        assigned_dets = []
        assigned_tids = set()
        
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] > 0.8: # IoU < 0.2, 拒绝匹配
                continue
            tid = track_ids[j]
            det = current_detections[i]
            
            # EMA Smoothing for Z, X
            old_z = self.tracks[tid]['z']
            old_x = self.tracks[tid]['x']
            
            smoothed_z = self.ema_alpha * det['z_raw'] + (1 - self.ema_alpha) * old_z
            smoothed_x = self.ema_alpha * det['x_raw'] + (1 - self.ema_alpha) * old_x
            
            # Calculate speed (vz)
            vz = (smoothed_z - old_z) / dt if dt > 0 else 0.0
            
            det['track_id'] = tid
            det['z'] = smoothed_z
            det['x'] = smoothed_x
            det['vz'] = self.tracks[tid].get('vz', 0) * 0.7 + vz * 0.3 # 平滑一下速度
            
            self.tracks[tid] = {'bbox': det['bbox'], 'z': smoothed_z, 'x': smoothed_x, 'vz': det['vz'], 'missed': 0}
            
            assigned_dets.append(i)
            assigned_tids.add(tid)
            
        # 未匹配上的新目标
        for i, det in enumerate(current_detections):
            if i not in assigned_dets:
                det['track_id'] = self.next_id
                det['z'] = det['z_raw']
                det['x'] = det['x_raw']
                det['vz'] = 0.0
                self.tracks[self.next_id] = {'bbox': det['bbox'], 'z': det['z'], 'x': det['x'], 'vz': 0.0, 'missed': 0}
                self.next_id += 1
                
        # 丢失的目标惩罚
        for tid in list(self.tracks.keys()):
            if tid not in assigned_tids:
                self.tracks[tid]['missed'] += 1
                if self.tracks[tid]['missed'] > 5: # 丢失5帧后删除
                    del self.tracks[tid]
                    
        return current_detections


class ObjectDetector:
    """YOLO 检测 + 单目测距的封装类。"""

    def __init__(self) -> None:
        # Load default model
        self.model = None
        
        # Determine default model path
        if hasattr(config, "MODEL") and hasattr(config.MODEL, "model_path_abs"):
            weights_path = str(config.MODEL.model_path_abs)
        else:
            project_root = Path(__file__).resolve().parents[1]
            weights_path = str((project_root / config.MODEL.MODEL_PATH).resolve())
            
        self.load_model(weights_path)

        # Initialize Estimator
        cam = config.CAMERA
        self.estimator = DistanceEstimator(
            fx=cam.FOCAL_LENGTH_X,
            fy=cam.FOCAL_LENGTH_Y,
            cx=cam.CENTER_X,
            cy=cam.CENTER_Y,
            camera_height=cam.CAMERA_HEIGHT,
        )
        
        self.bev_drawer = BEVDrawer(width=400, height=720, max_range_m=50.0)

        # Colors
        self.colors = {
            "warn": (0, 0, 255),  # 红色：报警
            "safe": (0, 255, 0),  # 绿色：安全
        }
        
        self.tracker = SimpleTracker(ema_alpha=0.2) # alpha 越小越平滑但延迟越高
        self.last_t = 0
        
        # 摄像头演示模式标志 (BEV 会缩小以适配近距离场景)
        self.camera_mode = False
        
        # 线程安全锁，防止并发推断打爆 GPU/CPU
        import threading
        self.lock = threading.Lock()

    def load_model(self, weights_path: str) -> bool:
        """加载/切换模型权重。"""
        try:
            print(f"Loading YOLO model: {weights_path}")
            self.model = YOLO(weights_path)
            # Warmup
            # self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False) 
            return True
        except Exception as e:
            print(f"Error loading model {weights_path}: {e}")
            return False

    def process_frame(self, frame) -> Tuple[Any, List[Dict[str, Any]], float]:
        """对单帧进行推理并返回 (Stitched_Image, Info, FPS)。"""
        import time
        start_t = time.time()

        if frame is None or self.model is None:
            return frame, [], 0.0
            
        annotated = frame  # 直接在原始帧上绘制，避免每帧做深拷贝的内存开销
        detection_info: List[Dict[str, Any]] = []

        # -------------------- 1) 推理 (使用线程锁护送) --------------------
        with self.lock:
            results = self.model.predict(frame, conf=config.MODEL.CONF_THRESHOLD, verbose=False)
        
        if results:
            r0 = results[0]
            if r0.boxes is not None:
                boxes = r0.boxes
                xyxy_np = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
                conf_np = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
                cls_np = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls
                
                warn_dist = getattr(config.SYSTEM, "WARN_DIST", 10.0)
                frame_h, frame_w = frame.shape[:2]

                # -------------------- 2) 遍历 & 测距 (暂存Raw) --------------------
                current_dets = []
                for i, box_xyxy in enumerate(xyxy_np):
                    x1, y1, x2, y2 = map(float, box_xyxy.tolist())
                    w = max(0.0, x2 - x1)
                    h = max(0.0, y2 - y1)
                    center_x = x1 + w / 2.0
                    center_y = y1 + h / 2.0
                    bbox_xywh = (center_x, center_y, w, h)
                    
                    cls_id = int(cls_np[i]) if cls_np is not None else -1
                    if self.model.names and cls_id in self.model.names:
                        cls_name = self.model.names[cls_id].lower()
                    else:
                        cls_name = "car"
                        
                    obj_height = config.CLASS_HEIGHTS.get(cls_name, config.CLASS_HEIGHTS.get("misc", 1.5))
                    
                    try:
                        geo = self.estimator.calculate(bbox_xywh, image_shape=(frame_h, frame_w), obj_height=obj_height, method="height")
                    except:
                        continue
                        
                    z = float(geo.get("z", float("nan")))
                    x = float(geo.get("x", float("nan")))
                    azimuth = float(geo.get("azimuth", float("nan")))
                    
                    # 过滤错误数值
                    if np.isnan(z) or z <= 0:
                        continue
                        
                    current_dets.append({
                        "id_raw": i, "cls_name": cls_name, "conf": float(conf_np[i]),
                        "bbox": bbox_xywh, "bbox_xyxy": (x1, y1, x2, y2),
                        "z_raw": z, "x_raw": x, "azimuth": azimuth
                    })
                    
                # -------------------- 3) 平滑追踪 & TTC 过滤 --------------------
                dt = start_t - self.last_t if self.last_t > 0 else 0.033
                self.last_t = start_t
                
                tracked_dets = self.tracker.update(current_dets, dt)
                
                for det in tracked_dets:
                    z = det['z']
                    x = det['x']
                    vz = det['vz'] # m/s
                    x1, y1, x2, y2 = det['bbox_xyxy']
                    cls_name = det['cls_name']
                    tid = det['track_id']
                    
                    # 行驶走廊规则：判断是否在路权内 (设定横向 +- 1.25m 为本车道)
                    LANE_WIDTH = 1.25
                    in_ego_lane = abs(x) < LANE_WIDTH
                    
                    # 核心 TTC (Time To Collision) 计算
                    ttc = 999.0
                    # 如果车辆相对本车是靠近的 (vz < -0.5) 且位于本车道，计算 TTC
                    if in_ego_lane and vz < -0.5:
                        ttc = z / abs(vz)
                        
                    # 结合传统距离阈值与动态 TTC
                    ttc_limit = getattr(config.SYSTEM, "TTC_THRESHOLD", 2.5)
                    dist_limit = getattr(config.SYSTEM, "WARN_DIST", 3.0)
                    is_warning = in_ego_lane and (ttc < ttc_limit or z < dist_limit)
                    
                    color = self.colors["warn"] if is_warning else self.colors["safe"]
                    
                    # 画框
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    # Draw text: [ID] 类别 | (X, Z, Angle)
                    angle = det['azimuth']
                    text = f"#{tid} {cls_name.upper()} | X:{x:.2f}m, Z:{z:.2f}m, A:{angle:.1f}deg".strip()
                    
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    text_bg_y1 = max(0, int(y1) - th - 10)
                    cv2.rectangle(annotated, (int(x1), text_bg_y1), (int(x1) + tw + 4, int(y1)), (0, 0, 0), -1)
                    cv2.putText(annotated, text, (int(x1) + 2, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    # 为了在鸟瞰图区分旁车道和本车道，我们在抛给前端的信息中加一个标注或者让前端根据 x 取舍
                    detection_info.append({
                        "id": tid, "class_name": cls_name, "z": z, "x": x, "azimuth": det['azimuth'],
                        "is_warning": is_warning, "confidence": det['conf']
                    })



        # -------------------- 3) 生成 BEV --------------------
        # 强制将输出统一为 720p 高度，以保证 BEV 的比例尺视野（120米）固定不变
        # 否则低分辨率视频会导致 BEV 很短
        TARGET_H = 720
        
        h, w = annotated.shape[:2]
        if h != TARGET_H:
            scale = TARGET_H / float(h)
            new_w = int(w * scale)
            annotated_resized = cv2.resize(annotated, (new_w, TARGET_H))
        else:
            annotated_resized = annotated
            
        self.bev_drawer.height = TARGET_H
        self.bev_drawer.ego_y = TARGET_H - 50
        
        # 摄像头模式下缩小 BEV 前方显示距离范围（适配玩具车近距离场景）
        if self.camera_mode:
            self.bev_drawer.max_range_m = 3.0   # 最远只显示 3 米
        else:
            self.bev_drawer.max_range_m = 50.0  # 正常模式 50 米
        
        bev_img = self.bev_drawer.draw(detection_info)
        
        # -------------------- 4) 拼接 (Split-Screen) --------------------
        # 水平拼接： [Frame] [BEV]
        combined = np.hstack((annotated_resized, bev_img))
        
        cost_time = time.time() - start_t
        fps = 1.0 / cost_time if cost_time > 0 else 0.0
        
        # -------------------- 5) 在左上角绘制实时 FPS 水印 --------------------
        fps_text = f"FPS: {fps:.1f} (YOLO26)"
        cv2.rectangle(combined, (8, 8), (160, 40), (0, 0, 0), -1)
        cv2.putText(combined, fps_text, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return combined, detection_info, fps
