import cv2
import numpy as np
import traceback

try:
    from core.yolop_detector import YOLOPDetector
    det = YOLOPDetector()
    print("Hybrid Detector initialized")
    
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
    res, info, fps = det.process_frame(dummy_frame)
    if res is not None:
        cv2.imwrite('test_yolop_output.jpg', res)
        print('SUCCESS: test_yolop_output.jpg saved. FPS:', fps)
    else:
        print('FAILED: res is None')
except Exception as e:
    traceback.print_exc()
