"""
人脸识别模块

使用 face_recognition 库进行人脸识别
通过比较人脸编码向量进行身份验证

作者: 课程设计
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional


class FaceRecognizer:
    """
    人脸识别器类
    
    使用 face_recognition 库进行人脸识别
    支持注册新用户和识别已知用户
    """
    
    def __init__(self, tolerance: float = 0.6):
        """
        初始化人脸识别器
        
        Args:
            tolerance: 匹配阈值，值越小越严格（0.0-1.0）
                      0.6 是常用的默认值
        """
        self.tolerance = tolerance
        
        try:
            import face_recognition
            self.face_recognition = face_recognition
            print(f"[人脸识别器] 初始化成功，阈值: {tolerance}")
        except ImportError:
            print("[人脸识别器] 错误: 未安装 face_recognition 库")
            print("[人脸识别器] 请运行: pip install face_recognition")
            raise
        
        # 存储已知人脸的编码和对应ID
        self.known_encodings: List[np.ndarray] = []
        self.known_ids: List[int] = []
    
    def load_encodings(self, encodings: List[np.ndarray], ids: List[int]):
        """
        加载已知人脸编码
        
        Args:
            encodings: 人脸编码列表
            ids: 对应的ID列表
        """
        self.known_encodings = encodings
        self.known_ids = ids
        print(f"[人脸识别器] 加载了 {len(encodings)} 个已知人脸")
    
    def add_encoding(self, encoding: np.ndarray, person_id: int):
        """
        添加新人脸编码
        
        Args:
            encoding: 人脸编码向量
            person_id: 对应的人员ID
        """
        self.known_encodings.append(encoding)
        self.known_ids.append(person_id)
    
    def encode_face(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        对图像中的人脸进行编码
        
        Args:
            image: OpenCV BGR 图像 (numpy array)
            
        Returns:
            人脸编码向量，未检测到人脸返回 None
        """
        # 转换为 RGB 格式
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 获取人脸位置
        face_locations = self.face_recognition.face_locations(rgb_image)
        
        if not face_locations:
            return None
        
        # 编码第一张检测到的人脸
        encoding = self.face_recognition.face_encodings(rgb_image, face_locations)[0]
        
        return encoding
    
    def recognize(self, encoding: np.ndarray) -> Tuple[int, float]:
        """
        识别人脸编码
        
        Args:
            encoding: 待识别的人脸编码向量
            
        Returns:
            (person_id, distance) 元组
            person_id: 识别到的人员ID，未识别返回 -1
            distance: 与最佳匹配的欧氏距离
        """
        if not self.known_encodings:
            print("[人脸识别器] 警告: 没有已知人脸数据")
            return -1, 1.0
        
        # 计算与所有已知人脸的距离
        distances = self.face_recognition.face_distance(self.known_encodings, encoding)
        
        # 找到最小距离
        min_distance_index = np.argmin(distances)
        min_distance = distances[min_distance_index]
        
        print(f"[人脸识别器] 最小距离: {min_distance:.4f}, 阈值: {self.tolerance}")
        
        # 如果距离小于阈值，认为识别成功
        if min_distance < self.tolerance:
            person_id = self.known_ids[min_distance_index]
            print(f"[人脸识别器] 识别成功: ID={person_id}, 距离={min_distance:.4f}")
            return person_id, min_distance
        else:
            print(f"[人脸识别器] 识别失败: 距离 {min_distance:.4f} 超过阈值")
            return -1, min_distance
    
    def recognize_in_image(self, image: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], int, float]]:
        """
        识别图像中的所有人脸
        
        Args:
            image: OpenCV BGR 图像
            
        Returns:
            识别结果列表，每项为 (face_location, person_id, distance)
        """
        # 转换为 RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 检测人脸位置
        face_locations = self.face_recognition.face_locations(rgb_image)
        
        if not face_locations:
            return []
        
        # 编码所有人脸
        face_encodings = self.face_recognition.face_encodings(rgb_image, face_locations)
        
        results = []
        
        for i, face_encoding in enumerate(face_encodings):
            person_id, distance = self.recognize(face_encoding)
            
            # 转换为 (left, top, right, bottom) 格式
            top, right, bottom, left = face_locations[i]
            face_location = (left, top, right, bottom)
            
            results.append((face_location, person_id, distance))
        
        return results
    
    def compare_faces(self, encoding1: np.ndarray, encoding2: np.ndarray) -> Tuple[bool, float]:
        """
        比较两个人脸编码
        
        Args:
            encoding1: 第一个编码向量
            encoding2: 第二个编码向量
            
        Returns:
            (is_same, distance) 元组
        """
        distance = np.linalg.norm(encoding1 - encoding2)
        is_same = distance < self.tolerance
        
        return is_same, distance
    
    def get_encoding_count(self) -> int:
        """
        获取已知人脸数量
        """
        return len(self.known_encodings)
    
    def clear_encodings(self):
        """
        清空所有已知人脸编码
        """
        self.known_encodings = []
        self.known_ids = []
        print("[人脸识别器] 已清空所有编码")


# 测试代码
if __name__ == "__main__":
    print("人脸识别器测试")
    
    recognizer = FaceRecognizer(tolerance=0.6)
    
    # 打开摄像头测试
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
        
        # 检测并识别
        results = recognizer.recognize_in_image(frame)
        
        # 绘制结果
        for face_location, person_id, distance in results:
            left, top, right, bottom = face_location
            
            if person_id >= 0:
                name = f"ID: {person_id}"
                color = (0, 255, 0)  # 绿色
            else:
                name = "Unknown"
                color = (0, 0, 255)  # 红色
            
            # 绘制框
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # 绘制标签
            cv2.putText(frame, name, (left, top - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 显示
        cv2.imshow("Face Recognition", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("[完成] 测试结束")
