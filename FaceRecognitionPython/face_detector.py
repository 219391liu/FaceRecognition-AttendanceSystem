"""
人脸检测模块

使用 face_recognition 库进行人脸检测
基于 dlib 的 CNN 或 HOG 模型

作者: 课程设计
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


class FaceDetector:
    """
    人脸检测器类
    
    使用 face_recognition 库检测图像中的人脸位置
    """
    
    def __init__(self, model_type: str = "hog"):
        """
        初始化人脸检测器
        
        Args:
            model_type: 检测模型类型，"hog" 或 "cnn"
                      HOG 速度更快，CNN 准确率更高
        """
        self.model_type = model_type
        
        try:
            import face_recognition
            self.face_recognition = face_recognition
            print("[人脸检测器] 初始化成功，使用模型:", model_type)
        except ImportError:
            print("[人脸检测器] 错误: 未安装 face_recognition 库")
            print("[人脸检测器] 请运行: pip install face_recognition")
            raise
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        检测图像中的人脸
        
        Args:
            image: OpenCV BGR 图像 (numpy array)
            
        Returns:
            人脸区域列表，每个元素为 (top, right, bottom, left) 元组
        """
        # 转换为 RGB 格式（face_recognition 需要 RGB）
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 检测人脸位置
        if self.model_type == "cnn":
            # CNN 模型，更准确但更慢
            face_locations = self.face_recognition.face_locations(
                rgb_image, model="cnn"
            )
        else:
            # HOG 模型，速度更快
            face_locations = self.face_recognition.face_locations(
                rgb_image, model="hog"
            )
        
        # 转换为 (left, top, right, bottom) 格式，便于 OpenCV 绘制
        converted_locations = []
        for top, right, bottom, left in face_locations:
            converted_locations.append((left, top, right, bottom))
        
        print(f"[人脸检测器] 检测到 {len(converted_locations)} 个人脸")
        return converted_locations
    
    def detect_largest_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        检测最大的人脸
        
        Args:
            image: OpenCV BGR 图像
            
        Returns:
            最大人脸区域 (left, top, right, bottom)，未检测到返回 None
        """
        faces = self.detect_faces(image)
        
        if not faces:
            return None
        
        # 找到面积最大的人脸
        largest = None
        max_area = 0
        
        for face in faces:
            left, top, right, bottom = face
            area = (right - left) * (bottom - top)
            if area > max_area:
                max_area = area
                largest = face
        
        return largest
    
    def get_face_chip(self, image: np.ndarray, face_location: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        裁剪出人脸区域
        
        Args:
            image: OpenCV BGR 图像
            face_location: 人脸位置 (left, top, right, bottom)
            
        Returns:
            裁剪后的人脸图像，未检测到返回 None
        """
        left, top, right, bottom = face_location
        
        # 添加一些边距
        height, width = image.shape[:2]
        padding_x = int((right - left) * 0.2)
        padding_y = int((bottom - top) * 0.2)
        
        # 确保不超出图像边界
        left = max(0, left - padding_x)
        top = max(0, top - padding_y)
        right = min(width, right + padding_x)
        bottom = min(height, bottom + padding_y)
        
        face_chip = image[top:bottom, left:right]
        
        return face_chip
    
    @staticmethod
    def draw_faces(image: np.ndarray, face_locations: List[Tuple[int, int, int, int]], 
                   names: List[str] = None, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        在图像上绘制人脸框和标签
        
        Args:
            image: OpenCV BGR 图像
            face_locations: 人脸位置列表
            names: 对应的姓名列表
            color: 框的颜色 (B, G, R)
            
        Returns:
            绘制后的图像
        """
        result = image.copy()
        
        for i, face_location in enumerate(face_locations):
            left, top, right, bottom = face_location
            
            # 绘制矩形框
            cv2.rectangle(result, (left, top), (right, bottom), color, 2)
            
            # 绘制标签背景
            if names and i < len(names):
                name = names[i]
            else:
                name = "Unknown"
            
            # 计算标签位置（在框上方或下方）
            label_y = top - 10 if top > 20 else bottom + 20
            
            # 绘制标签背景
            (label_width, label_height), baseline = cv2.getTextSize(
                name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            cv2.rectangle(result, 
                         (left, label_y - label_height - 5), 
                         (left + label_width, label_y), 
                         color, -1)
            
            # 绘制标签文字
            cv2.putText(result, name, (left, label_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result


# 测试代码
if __name__ == "__main__":
    print("人脸检测模块测试")
    
    # 打开摄像头测试
    detector = FaceDetector(model_type="hog")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[错误] 无法打开摄像头")
        exit()
    
    print("[提示] 按 'q' 键退出")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[错误] 无法读取摄像头画面")
            break
        
        # 检测人脸
        faces = detector.detect_faces(frame)
        
        # 绘制结果
        result = detector.draw_faces(frame, faces)
        
        # 显示
        cv2.imshow("Face Detection", result)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("[完成] 测试结束")
