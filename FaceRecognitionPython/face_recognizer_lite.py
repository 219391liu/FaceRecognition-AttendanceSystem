"""
OpenCV 人脸识别器 - 轻量版
使用 OpenCV 自带的 LBPH 算法
"""

import os
import cv2
import numpy as np
import hashlib


class FaceRecognizer:
    """使用 LBPH 算法的人脸识别器"""

    def __init__(self, data_dir="data"):
        # 确保使用绝对路径
        if not os.path.isabs(data_dir):
            self.data_dir = os.path.join(os.path.dirname(__file__), data_dir)
        else:
            self.data_dir = data_dir
        
        self.faces_dir = os.path.join(self.data_dir, "faces")
        
        # 确保目录存在
        os.makedirs(self.faces_dir, exist_ok=True)
        
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,
            neighbors=8,
            grid_x=8,
            grid_y=8,
            threshold=100.0
        )
        
        self.label_ids = {}  # user_id -> {name, label}
        self.is_trained = False
        
        # 尝试加载已保存的标签映射
        self._load_labels()
        
        # 如果有人脸数据，则训练
        self._train()

    def _get_user_dir(self, user_id):
        """获取用户的人脸图片目录"""
        return os.path.join(self.faces_dir, str(user_id))

    def _create_label(self, name, user_id):
        """创建唯一标签"""
        key = f"{name}_{user_id}".encode()
        hash_val = int(hashlib.md5(key).hexdigest()[:8], 16)
        return hash_val % 10000

    def _load_labels(self):
        """加载标签映射"""
        info_file = os.path.join(self.data_dir, "info.json")
        if os.path.exists(info_file):
            try:
                import json
                with open(info_file, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                    for user_id, data in info.items():
                        self.label_ids[user_id] = {
                            'name': data.get('name', ''),
                            'label': self._create_label(data.get('name', ''), user_id)
                        }
                print(f"[识别器] 加载了 {len(self.label_ids)} 个用户")
            except Exception as e:
                print(f"[识别器] 加载标签失败: {e}")

    def _save_labels(self):
        """保存标签映射"""
        os.makedirs(self.data_dir, exist_ok=True)
        info_file = os.path.join(self.data_dir, "info.json")
        try:
            import json
            info = {}
            for user_id, data in self.label_ids.items():
                info[user_id] = {'name': data['name']}
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(info, f, ensure_ascii=False, indent=2)
            print(f"[识别器] 保存了 {len(self.label_ids)} 个用户")
        except Exception as e:
            print(f"[识别器] 保存标签失败: {e}")

    def register_user(self, name, user_id, face_images):
        """注册新用户"""
        user_dir = self._get_user_dir(user_id)
        os.makedirs(user_dir, exist_ok=True)

        # 保存人脸图像
        saved_count = 0
        for face in face_images:
            if face is not None and face.size > 0:
                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (200, 200))
                filename = os.path.join(user_dir, f"face_{saved_count}.jpg")
                cv2.imwrite(filename, gray)
                saved_count += 1

        print(f"[识别器] 为用户 {name} 保存了 {saved_count} 张照片")

        # 更新标签映射
        if user_id not in self.label_ids:
            self.label_ids[user_id] = {
                'name': name,
                'label': self._create_label(name, user_id)
            }
            self._save_labels()

        # 重新训练
        self._train()
        return True

    def _train(self):
        """训练识别模型"""
        faces = []
        labels = []

        if not os.path.exists(self.faces_dir):
            print("[识别器] 人脸目录不存在")
            return

        for user_id in os.listdir(self.faces_dir):
            user_dir = os.path.join(self.faces_dir, user_id)
            if not os.path.isdir(user_dir):
                continue

            # 获取该用户的标签
            if user_id in self.label_ids:
                label = self.label_ids[user_id]['label']
            else:
                label = self._create_label('', user_id)

            for img_file in os.listdir(user_dir):
                if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(user_dir, img_file)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        faces.append(img)
                        labels.append(label)

        if faces:
            print(f"[识别器] 训练数据: {len(faces)} 张图片, {len(set(labels))} 个人")
            self.recognizer.train(faces, np.array(labels))
            self.is_trained = True
        else:
            print("[识别器] 没有训练数据")

    def recognize(self, face_image):
        """识别人脸"""
        if not self.is_trained:
            return None, None, None

        try:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (200, 200))
            label, confidence = self.recognizer.predict(gray)
            
            # 反向查找
            for user_id, info in self.label_ids.items():
                if info['label'] == label:
                    return info['name'], user_id, confidence
            
            return None, None, None
        except Exception as e:
            print(f"[识别器] 识别错误: {e}")
            return None, None, None

    def get_user_count(self):
        """获取已注册用户数"""
        if not os.path.exists(self.faces_dir):
            return 0
        return len([f for f in os.listdir(self.faces_dir) if os.path.isdir(os.path.join(self.faces_dir, f))])

    def delete_user(self, user_id):
        """删除用户"""
        user_dir = self._get_user_dir(user_id)
        if os.path.exists(user_dir):
            import shutil
            shutil.rmtree(user_dir)
            if user_id in self.label_ids:
                del self.label_ids[user_id]
                self._save_labels()
            self._train()
            return True
        return False
