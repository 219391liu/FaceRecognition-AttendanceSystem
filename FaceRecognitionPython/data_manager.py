"""
数据管理模块

负责人脸数据的持久化存储和加载
使用 JSON 文件存储人员信息
人脸图片存储在 faces 目录中

作者: 课程设计
"""

import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class PersonInfo:
    """
    人员信息数据类
    """
    id: int
    name: str
    student_id: str
    face_paths: List[str]
    created_at: str


class DataManager:
    """
    数据管理器
    
    负责：
    1. 人员信息的增删改查
    2. 人脸图片的保存和加载
    3. 人脸编码的序列化存储
    """
    
    def __init__(self, data_path: str = "data"):
        """
        初始化数据管理器
        
        Args:
            data_path: 数据目录路径
        """
        self.data_path = data_path
        self.info_file = os.path.join(data_path, "info.json")
        self.faces_dir = os.path.join(data_path, "faces")
        
        # 确保目录存在
        self._ensure_directories()
        
        # 加载已有数据
        self.persons: List[PersonInfo] = []
        self.next_id = 1
        self.load_data()
        
        print(f"[数据管理器] 初始化完成，数据目录: {data_path}")
    
    def _ensure_directories(self):
        """确保数据目录存在"""
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path)
            print(f"[数据管理器] 创建数据目录: {self.data_path}")
        
        if not os.path.exists(self.faces_dir):
            os.makedirs(self.faces_dir)
            print(f"[数据管理器] 创建人脸目录: {self.faces_dir}")
    
    def load_data(self):
        """
        从 JSON 文件加载数据
        """
        if not os.path.exists(self.info_file):
            print("[数据管理器] 信息文件不存在，将创建新文件")
            return
        
        try:
            with open(self.info_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 加载人员信息
            self.persons = [PersonInfo(**p) for p in data.get('persons', [])]
            
            # 设置下一个 ID
            if self.persons:
                self.next_id = max(p.id for p in self.persons) + 1
            else:
                self.next_id = 1
            
            print(f"[数据管理器] 加载了 {len(self.persons)} 条人员记录")
            
        except Exception as e:
            print(f"[数据管理器] 加载数据失败: {e}")
            self.persons = []
            self.next_id = 1
    
    def save_data(self):
        """
        保存数据到 JSON 文件
        """
        try:
            data = {
                'persons': [asdict(p) for p in self.persons]
            }
            
            with open(self.info_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            
            print(f"[数据管理器] 保存了 {len(self.persons)} 条记录")
            
        except Exception as e:
            print(f"[数据管理器] 保存数据失败: {e}")
    
    def add_person(self, name: str, student_id: str) -> int:
        """
        添加新人员（不包含人脸）
        
        Args:
            name: 姓名
            student_id: 学号
            
        Returns:
            人员ID
        """
        # 检查学号是否已存在
        if self.get_person_by_student_id(student_id):
            print(f"[数据管理器] 学号 {student_id} 已存在")
            return -1
        
        person_id = self.next_id
        self.next_id += 1
        
        person = PersonInfo(
            id=person_id,
            name=name,
            student_id=student_id,
            face_paths=[],
            created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        self.persons.append(person)
        self.save_data()
        
        print(f"[数据管理器] 添加人员: ID={person_id}, 姓名={name}")
        return person_id
    
    def add_face_path(self, person_id: int, face_path: str):
        """
        为人员添加人脸图片路径
        
        Args:
            person_id: 人员ID
            face_path: 人脸图片路径
        """
        person = self.get_person_by_id(person_id)
        if person:
            person.face_paths.append(face_path)
            self.save_data()
            print(f"[数据管理器] 为 ID={person_id} 添加人脸: {face_path}")
        else:
            print(f"[数据管理器] 人员 ID={person_id} 不存在")
    
    def get_person_by_id(self, person_id: int) -> Optional[PersonInfo]:
        """
        根据ID获取人员信息
        
        Args:
            person_id: 人员ID
            
        Returns:
            人员信息，未找到返回 None
        """
        for person in self.persons:
            if person.id == person_id:
                return person
        return None
    
    def get_person_by_student_id(self, student_id: str) -> Optional[PersonInfo]:
        """
        根据学号获取人员信息
        
        Args:
            student_id: 学号
            
        Returns:
            人员信息，未找到返回 None
        """
        for person in self.persons:
            if person.student_id == student_id:
                return person
        return None
    
    def get_person_by_name(self, name: str) -> List[PersonInfo]:
        """
        根据姓名查找人员
        
        Args:
            name: 姓名
            
        Returns:
            匹配的人员列表
        """
        return [p for p in self.persons if name in p.name]
    
    def get_all_persons(self) -> List[PersonInfo]:
        """
        获取所有人员信息
        
        Returns:
            人员列表
        """
        return self.persons.copy()
    
    def get_person_count(self) -> int:
        """
        获取人员数量
        
        Returns:
            人员数量
        """
        return len(self.persons)
    
    def remove_person(self, person_id: int) -> bool:
        """
        删除人员
        
        Args:
            person_id: 人员ID
            
        Returns:
            是否删除成功
        """
        for i, person in enumerate(self.persons):
            if person.id == person_id:
                # 删除人脸图片文件
                for face_path in person.face_paths:
                    if os.path.exists(face_path):
                        try:
                            os.remove(face_path)
                            print(f"[数据管理器] 删除人脸文件: {face_path}")
                        except Exception as e:
                            print(f"[数据管理器] 删除文件失败: {e}")
                
                # 删除记录
                self.persons.pop(i)
                self.save_data()
                print(f"[数据管理器] 删除人员: ID={person_id}")
                return True
        
        return False
    
    def update_person(self, person_id: int, name: str = None, student_id: str = None) -> bool:
        """
        更新人员信息
        
        Args:
            person_id: 人员ID
            name: 新姓名（可选）
            student_id: 新学号（可选）
            
        Returns:
            是否更新成功
        """
        person = self.get_person_by_id(person_id)
        if not person:
            return False
        
        if name:
            person.name = name
        if student_id:
            # 检查学号是否冲突
            existing = self.get_person_by_student_id(student_id)
            if existing and existing.id != person_id:
                print(f"[数据管理器] 学号 {student_id} 已被使用")
                return False
            person.student_id = student_id
        
        self.save_data()
        print(f"[数据管理器] 更新人员: ID={person_id}")
        return True
    
    def generate_face_path(self, person_id: int, index: int) -> str:
        """
        生成人脸图片保存路径
        
        Args:
            person_id: 人员ID
            index: 图片序号
            
        Returns:
            完整文件路径
        """
        filename = f"{person_id}_{index}.jpg"
        return os.path.join(self.faces_dir, filename)
    
    def get_next_face_index(self, person_id: int) -> int:
        """
        获取下一个可用的图片序号
        
        Args:
            person_id: 人员ID
            
        Returns:
            下一个序号
        """
        person = self.get_person_by_id(person_id)
        if person:
            return len(person.face_paths)
        return 0
    
    def exists_by_student_id(self, student_id: str) -> bool:
        """
        检查学号是否存在
        
        Args:
            student_id: 学号
            
        Returns:
            是否存在
        """
        return self.get_person_by_student_id(student_id) is not None
    
    def get_name_by_id(self, person_id: int) -> str:
        """
        根据ID获取姓名
        
        Args:
            person_id: 人员ID
            
        Returns:
            姓名，未找到返回 None
        """
        person = self.get_person_by_id(person_id)
        return person.name if person else None


# 测试代码
if __name__ == "__main__":
    print("数据管理器测试")
    
    # 创建测试数据目录
    test_dir = "test_data"
    
    # 初始化数据管理器
    dm = DataManager(test_dir)
    
    # 添加测试人员
    person_id = dm.add_person("张三", "2023001")
    if person_id > 0:
        # 添加人脸路径
        face_path = dm.generate_face_path(person_id, 0)
        dm.add_face_path(person_id, face_path)
    
    # 获取所有人员
    persons = dm.get_all_persons()
    print(f"\n已注册人员数量: {len(persons)}")
    for p in persons:
        print(f"  {p.id}: {p.name} ({p.student_id})")
    
    # 清理测试数据
    import shutil
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
        print("\n[完成] 测试数据已清理")
