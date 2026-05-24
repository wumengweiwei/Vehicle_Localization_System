import cv2
import numpy as np
import config

class BEVDrawer:
    """鸟瞰图 (Bird's Eye View) 绘制器。"""

    def __init__(self, width: int = 400, height: int = 720, max_range_m: float = 50.0) -> None:
        """
        Args:
            width: BEV 画布宽度 (像素)
            height: BEV 画布高度 (像素)
            max_range_m: 最大显示距离 (米)，默认 50m
        """
        self.width = width
        self.height = height
        self.max_range_m = max_range_m
        
        # 颜色定义 (BGR)
        self.COLOR_BG      = (20, 20, 25)        # 深灰近黑背景
        self.COLOR_EGO      = (0, 200, 255)       # 本车 (亮橙黄)
        self.COLOR_GRID     = (50, 50, 55)        # 细微网格线
        self.COLOR_GRID_TXT = (120, 120, 120)     # 网格文本
        self.COLOR_LANE_BG  = (30, 50, 30)        # 行驶走廊背景 (暗绿)
        self.COLOR_LANE_EDGE= (60, 160, 60)       # 行驶走廊边界 (亮绿)
        self.LANE_WIDTH_M   = 3.5                 # 常见车道宽度 (米)
        
        # 预计算中心线
        self.cx = self.width // 2
        
        # 原点位置：本车绘制在底部向上 30px 处
        self.ego_y_offset = 30
        
        # 标志牌角标
        self.label = "实况"
        
        # 动画帧计数器
        self.frame_count = 0

    @property
    def ppm(self) -> float:
        """每米对应多少像素 (动态计算)"""
        usable_height = self.height - self.ego_y_offset - 10
        return usable_height / self.max_range_m

    def draw(self, objects: list[dict]) -> np.ndarray:
        """根据检测结果列表绘制 BEV 图。"""
        self.frame_count += 1
        ego_y = self.height - self.ego_y_offset
        ppm = self.ppm
        
        # 1. 创建画布
        canvas = np.full((self.height, self.width, 3), self.COLOR_BG, dtype=np.uint8)
        
        # 2. 绘制本车行驶走廊 (Ego-Lane)
        lane_px_half = int(self.LANE_WIDTH_M / 2.0 * ppm)
        lane_x1 = max(0, self.cx - lane_px_half)
        lane_x2 = min(self.width, self.cx + lane_px_half)
        
        # 走廊半透明渐变底色 (模拟向前的景深感，近端亮，远端暗)
        lane_actual_w = lane_x2 - lane_x1
        if ego_y > 0 and lane_actual_w > 0:
            gradient = np.linspace(0.1, 1.0, ego_y).reshape(-1, 1, 1)
            lane_bg = np.full((ego_y, lane_actual_w, 3), self.COLOR_LANE_BG, dtype=np.uint8)
            lane_bg = (lane_bg * gradient).astype(np.uint8)
            canvas[0:ego_y, lane_x1:lane_x2] = lane_bg
        
        # 3. 绘制网格与车道线（固定距离标线）
        # 自适应网格步长：距离范围小时用更细的网格
        if self.max_range_m <= 5:
            grid_step_m = 1
        elif self.max_range_m <= 20:
            grid_step_m = 5
        else:
            grid_step_m = 10
        
        for dist_base in range(0, int(self.max_range_m) + 1, grid_step_m):
            if dist_base <= 0 or dist_base > self.max_range_m: 
                continue
            y = int(ego_y - dist_base * ppm)
            if y < 0 or y > ego_y:
                continue
            
            # 使用渐变透明度（近处清晰，远处模糊）
            alpha = max(0.1, min(1.0, y / ego_y))
            color_grid = (int(self.COLOR_GRID[0] * alpha), int(self.COLOR_GRID[1] * alpha), int(self.COLOR_GRID[2] * alpha))
            
            # 横线
            cv2.line(canvas, (0, y), (self.width, y), color_grid, 1)
            # 距离标注
            color_txt = (int(self.COLOR_GRID_TXT[0] * alpha), int(self.COLOR_GRID_TXT[1] * alpha), int(self.COLOR_GRID_TXT[2] * alpha))
            cv2.putText(canvas, f"{dist_base}m", (5, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color_txt, 1)
                
        # 纵向中轴线和车道边界线（静态虚线）
        dash_len = 16
        dash_gap = 32
        
        for y_pos in range(0, ego_y, dash_gap):
            start_y = y_pos
            end_y = min(y_pos + dash_len, ego_y)
            if start_y < end_y:
                # 取中点计算透明度
                mid_y = (start_y + end_y) / 2
                alpha = max(0.1, min(1.0, mid_y / ego_y))
                
                # 中轴线颜色渐变
                color_axis = (int(self.COLOR_GRID[0] * alpha), int(self.COLOR_GRID[1] * alpha), int(self.COLOR_GRID[2] * alpha))
                cv2.line(canvas, (self.cx, start_y), (self.cx, end_y), color_axis, 1)
                
                # 边界线颜色渐变
                color_edge = (int(self.COLOR_LANE_EDGE[0] * alpha), int(self.COLOR_LANE_EDGE[1] * alpha), int(self.COLOR_LANE_EDGE[2] * alpha))
                cv2.line(canvas, (lane_x1, start_y), (lane_x1, end_y), color_edge, 2)
                cv2.line(canvas, (lane_x2, start_y), (lane_x2, end_y), color_edge, 2)

        # 4. 绘制本车 (三角形)
        pt1 = (self.cx, ego_y - 14)
        pt2 = (self.cx - 8, ego_y + 6)
        pt3 = (self.cx + 8, ego_y + 6)
        triangle_cnt = np.array([pt1, pt2, pt3])
        cv2.drawContours(canvas, [triangle_cnt], 0, self.COLOR_EGO, -1)
        cv2.drawContours(canvas, [triangle_cnt], 0, (255, 255, 255), 1)
        
        # 5. 绘制目标
        for obj in objects:
            z = obj.get('z', float('nan'))
            x = obj.get('x', float('nan'))
            
            if np.isnan(z) or np.isnan(x) or z <= 0:
                continue
            
            # 超出显示距离的目标不画（避免越界）
            if z > self.max_range_m:
                continue
                
            # 坐标映射
            px = int(self.cx + x * ppm)
            py = int(ego_y - z * ppm)
            
            # 越界修正
            px = max(8, min(self.width - 8, px))
            py = max(8, min(self.height - 8, py))
            
            # 连接线 (浅色虚线效果)
            line_color = (60, 60, 60)
            cv2.line(canvas, (self.cx, ego_y), (px, py), line_color, 1, cv2.LINE_AA)
            
            # 绘制目标点
            is_warn = obj.get('is_warning', False)
            color = (0, 0, 255) if is_warn else (255, 160, 50)  # 红/蓝橙
            
            # 距离越近点越大
            radius = 5 + int(20.0 / (z + 1.0))
            radius = min(10, max(4, radius))
            
            # 外圈光晕
            cv2.circle(canvas, (px, py), radius + 2, (40, 40, 45), -1)
            cv2.circle(canvas, (px, py), radius, color, -1)
            
            # 距离文本
            label = f"{z:.0f}m"
            cv2.putText(canvas, label, (px + radius + 3, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

        return canvas

