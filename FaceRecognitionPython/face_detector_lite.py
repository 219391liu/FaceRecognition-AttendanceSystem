"""
人脸检测器 - 轻量版
使用 OpenCV 自带的 Haar 级联分类器
"""

import cv2
import numpy as np
import os


class FaceDetector:
    """使用 Haar 级联的人脸检测"""

    def __init__(self):
        # 获取 Haar 级联分类器路径
        # 优先使用本地文件（避免中文路径问题）
        script_dir = os.path.dirname(os.path.abspath(__file__))
        local_cascade = os.path.join(script_dir, 'haarcascades', 'haarcascade_frontalface_default.xml')
        
        cascade_files = [
            local_cascade,  # 本地文件
            os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'),
        ]
        
        self.face_cascade = None
        for cascade_path in cascade_files:
            try:
                print(f"[检测器] 尝试加载: {cascade_path}")
                
                if not os.path.exists(cascade_path):
                    print(f"[检测器] 文件不存在，跳过")
                    continue
                    
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                
                if not self.face_cascade.empty():
                    print(f"[检测器] 成功加载!")
                    break
                else:
                    print(f"[检测器] 加载失败（空），继续尝试...")
                    self.face_cascade = None
                    
            except Exception as e:
                print(f"[检测器] 加载错误: {e}")
                continue
        
        if self.face_cascade is None or self.face_cascade.empty():
            raise RuntimeError("无法加载人脸检测级联分类器！")
        
        print("[检测器] 人脸检测器初始化完成")

    def detect_faces(self, frame, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """检测图像中的人脸"""
        if frame is None or frame.size == 0:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )

        return faces

    def get_largest_face(self, frame):
        """获取最大的一个人脸"""
        faces = self.detect_faces(frame)
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])

    def detect_and_crop(self, frame):
        """检测并裁剪人脸"""
        faces = self.detect_faces(frame)
        face_images = []

        for (x, y, w, h) in faces:
            expand = int(min(w, h) * 0.1)
            x1 = max(0, x - expand)
            y1 = max(0, y - expand)
            x2 = min(frame.shape[1], x + w + expand)
            y2 = min(frame.shape[0], y + h + expand)
            face = frame[y1:y2, x1:x2]
            face_images.append(face)

        return face_images

    @staticmethod
    def draw_face_box(frame, x, y, w, h, label="", color=(0, 255, 0), thickness=2):
        """在人脸周围绘制框"""
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

        if label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]

            cv2.rectangle(
                frame,
                (x, y - text_size[1] - 10),
                (x + text_size[0] + 10, y),
                color,
                -1
            )

            cv2.putText(
                frame,
                label,
                (x + 5, y - 5),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )
