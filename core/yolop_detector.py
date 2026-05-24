import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import config
from core.estimator import DistanceEstimator
from core.visualizer import BEVDrawer
from core.detector import SimpleTracker
from ultralytics import YOLO

class YOLOPDetector:
    """
    Hybrid Detector (并行双流):
    1. Uses Ultralytics YOLOv8 for robust object detection (cars, persons)
    2. Uses YOLOPv2 ONNX purely for Drivable Area & Lane Line Semantic Segmentation
    两个网络通过 ThreadPoolExecutor 并行推理，大幅缩短每帧耗时。
    """
    def __init__(self):
        project_root = Path(__file__).resolve().parents[1]
        
        # Load Ultralytics YOLOv8
        if hasattr(config, "MODEL") and hasattr(config.MODEL, "model_path_abs"):
            weights_path = str(config.MODEL.model_path_abs)
        else:
            weights_path = str((project_root / config.MODEL.MODEL_PATH).resolve())
        print(f"Loading YOLOv8 Detection model: {weights_path}")
        self.yolo_model = YOLO(weights_path)
        
        # Load YOLOPv2 ONNX for Segmentation
        self.yolop_path = str((project_root / "weights" / "yolopv2.onnx").resolve())
        self.yolop_session = None
        self.input_name = ""
        self.load_yolop()
        
        # Init components
        cam = config.CAMERA
        self.estimator = DistanceEstimator(
            fx=cam.FOCAL_LENGTH_X, fy=cam.FOCAL_LENGTH_Y,
            cx=cam.CENTER_X, cy=cam.CENTER_Y,
            camera_height=cam.CAMERA_HEIGHT,
        )
        self.bev_drawer = BEVDrawer(width=400, height=720, max_range_m=50.0)
        self.tracker = SimpleTracker(ema_alpha=0.2)
        self.last_t = 0
        
        # YOLOPv2 input size (standard for ONNX)
        self.img_size = (640, 384) # (width, height)
        self.colors = {"warn": (0, 0, 255), "safe": (0, 255, 0)}
        
        # 并行推理线程池（2个 worker，分别跑 YOLOv8 和 YOLOPv2）
        self.executor = ThreadPoolExecutor(max_workers=2)
        
    def load_yolop(self):
        try:
            print(f"Loading YOLOPv2 Segmentation ONNX: {self.yolop_path}")
            # 优先使用 CUDA GPU 加速（需要 onnxruntime-gpu 且系统有 CUDA 支持）
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.yolop_session = ort.InferenceSession(self.yolop_path, providers=providers)
            self.input_name = self.yolop_session.get_inputs()[0].name
            self.output_names = [o.name for o in self.yolop_session.get_outputs()]
            print(f"  -> ONNX active providers: {self.yolop_session.get_providers()}")
            return True
        except Exception as e:
            print("Failed to load YOLOPv2 ONNX:", e)
            return False
            
    def load_model(self, weights_path: str) -> bool:
        """加载/切换 YOLO 基础目标检测分支的模型权重。"""
        try:
            print(f"Loading YOLOv8 Detection model: {weights_path}")
            self.yolo_model = YOLO(weights_path)
            return True
        except Exception as e:
            print(f"Error loading model {weights_path}: {e}")
            return False
    
    # ---- 子任务 A: YOLOPv2 分割推理 ----
    def _run_yolop(self, frame, h_orig, w_orig):
        """在子线程中执行 YOLOPv2 语义分割"""
        da_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        ll_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        
        if self.yolop_session is None:
            return da_mask, ll_mask
        
        # Preprocess
        img = cv2.resize(frame, self.img_size, interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        
        # Inference
        outputs = self.yolop_session.run(self.output_names, {self.input_name: img})
        
        # Decode
        for out in outputs:
            if isinstance(out, np.ndarray):
                if len(out.shape) == 4 and out.shape[1] == 2:
                    da_seg = out[0]
                    da_mask_small = (da_seg[1] > da_seg[0]).astype(np.uint8)
                    da_mask = cv2.resize(da_mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
                elif len(out.shape) == 4 and out.shape[1] == 1:
                    ll_seg = out[0]
                    ll_mask_small = (ll_seg[0] > 0.5).astype(np.uint8)
                    ll_mask = cv2.resize(ll_mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        
        return da_mask, ll_mask
    
    # ---- 子任务 B: YOLOv8 检测推理 ----
    def _run_yolov8(self, frame):
        """在子线程中执行 YOLOv8 目标检测"""
        results = self.yolo_model.predict(frame, conf=config.MODEL.CONF_THRESHOLD, verbose=False)
        return results
            
    def process_frame(self, frame):
        start_t = time.time()
        if frame is None: return frame, [], 0.0
        
        h_orig, w_orig = frame.shape[:2]
        
        # ==================================================
        # ★ 并行推理：YOLOPv2 和 YOLOv8 同时提交到线程池 ★
        # ==================================================
        future_yolop = self.executor.submit(self._run_yolop, frame, h_orig, w_orig)
        future_yolov8 = self.executor.submit(self._run_yolov8, frame)
        
        # 等待两个任务都完成（总耗时 = max(YOLOPv2, YOLOv8) 而非两者之和）
        da_mask, ll_mask = future_yolop.result()
        results = future_yolov8.result()
        
        # ==========================================
        # 1. 绘制分割掩码
        # ==========================================
        annotated = frame.copy()
        
        # Drivable Area: cv2.addWeighted 高速叠加
        green_overlay = np.zeros_like(annotated)
        green_overlay[:, :] = (0, 180, 0)
        mask_3ch = cv2.merge([da_mask, da_mask, da_mask])
        blended = cv2.addWeighted(annotated, 0.7, green_overlay, 0.3, 0)
        np.copyto(annotated, blended, where=(mask_3ch == 1))
        
        # Lane Lines
        annotated[ll_mask == 1] = (0, 100, 255)
        
        # ==========================================
        # 2. YOLOv8 后处理 (Detection & ADAS)
        # ==========================================
        detection_info = []
        
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_np = boxes.xyxy.cpu().numpy()
            conf_np = boxes.conf.cpu().numpy()
            cls_np = boxes.cls.cpu().numpy()
            
            current_dets = []
            for i, box_xyxy in enumerate(xyxy_np):
                x1, y1, x2, y2 = map(float, box_xyxy.tolist())
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                center_x = x1 + w / 2.0
                center_y = y1 + h / 2.0
                bbox_xywh = (center_x, center_y, w, h)
                
                cls_id = int(cls_np[i])
                if self.yolo_model.names and cls_id in self.yolo_model.names:
                    cls_name = self.yolo_model.names[cls_id].lower()
                else:
                    cls_name = "car"
                    
                obj_height = config.CLASS_HEIGHTS.get(cls_name, config.CLASS_HEIGHTS.get("misc", 1.5))
                try:
                    geo = self.estimator.calculate(bbox_xywh, image_shape=(h_orig, w_orig), obj_height=obj_height, method="height")
                except: continue
                
                z = float(geo.get("z", float("nan")))
                x = float(geo.get("x", float("nan")))
                if np.isnan(z) or z <= 0: continue
                
                current_dets.append({
                    "id_raw": i, "cls_name": cls_name, "conf": float(conf_np[i]),
                    "bbox": bbox_xywh, "bbox_xyxy": (x1, y1, x2, y2),
                    "z_raw": z, "x_raw": x, "azimuth": float(geo.get("azimuth", 0.0))
                })
                
            # tracker and EMA
            dt = start_t - self.last_t if self.last_t > 0 else 0.033
            self.last_t = start_t
            
            tracked_dets = self.tracker.update(current_dets, dt)
            
            for det in tracked_dets:
                z = det['z']
                x = det['x']
                vz = det['vz']
                x1, y1, x2, y2 = det['bbox_xyxy']
                cls_name = det['cls_name']
                tid = det['track_id']
                
                # ADAS: Check if vehicle bottom is in YOLOP Drivable Area
                cx_bottom = int((x1 + x2) / 2)
                cy_bottom = min(int(y2), h_orig - 1)
                cx_bottom = max(0, min(cx_bottom, w_orig - 1))
                is_on_road = (da_mask[cy_bottom, cx_bottom] == 1)
                
                # ADAS: Ego-lane filtering (TTC + Road constraint)
                in_ego_lane = abs(x) < 1.25
                
                ttc = z / abs(vz) if (in_ego_lane and vz < -0.5) else 999.0
                ttc_limit = getattr(config.SYSTEM, "TTC_THRESHOLD", 2.5)
                dist_limit = getattr(config.SYSTEM, "WARN_DIST", 3.0)
                is_warning = in_ego_lane and (ttc < ttc_limit or z < dist_limit)
                
                color = self.colors["warn"] if is_warning else self.colors["safe"]
                
                # 精致边框：外层深色 + 内层亮色
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 3)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
                
                road_str = "Road" if getattr(det, 'is_on_road', is_on_road) else ""
                angle = det['azimuth']
                text = f"#{tid} {cls_name.upper()} | X:{x:.2f}m, Z:{z:.2f}m, A:{angle:.1f}deg {road_str}".strip()
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                text_bg_y1 = max(0, int(y1) - th - 10)
                cv2.rectangle(annotated, (int(x1), text_bg_y1), (int(x1) + tw + 6, int(y1)), (0, 0, 0), -1)
                cv2.putText(annotated, text, (int(x1) + 3, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                
                detection_info.append({
                    "id": tid, "class_name": cls_name, "z": z, "x": x, "azimuth": det['azimuth'],
                    "is_warning": is_warning, "confidence": det['conf']
                })
                
        # ==========================================
        # 3. Generating BEV Radar & HUD
        # ==========================================
        TARGET_H = 720
        scale = TARGET_H / float(h_orig) if h_orig != TARGET_H else 1.0
        new_w = int(w_orig * scale)
        annotated_resized = cv2.resize(annotated, (new_w, TARGET_H)) if scale != 1.0 else annotated
        
        self.bev_drawer.height = TARGET_H
        bev_img = self.bev_drawer.draw(detection_info)
        
        combined = np.hstack((annotated_resized, bev_img))
        
        cost_time = time.time() - start_t
        fps = 1.0 / cost_time if cost_time > 0 else 0.0
        
        fps_text = f"FPS: {fps:.1f} (YOLO26+YOLOPv2)"
        cv2.rectangle(combined, (8, 8), (280, 40), (0, 0, 0), -1)
        cv2.putText(combined, fps_text, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return combined, detection_info, fps
