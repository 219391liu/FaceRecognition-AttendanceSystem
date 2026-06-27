"""
图形用户界面模块

使用 Tkinter 构建人脸识别系统界面
支持注册和识别两个功能模块

作者: 课程设计
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from typing import Optional, Callable

from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from data_manager import DataManager


class CameraApp:
    """
    主应用程序类
    
    包含两个主要功能：
    1. 人脸注册
    2. 人脸识别
    """
    
    def __init__(self):
        """初始化应用程序"""
        # 初始化组件
        self.data_manager = DataManager("data")
        self.face_detector = FaceDetector(model_type="hog")
        self.face_recognizer = FaceRecognizer(tolerance=0.6)
        
        # 加载已有数据
        self.load_existing_data()
        
        # 摄像头相关
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.camera_thread: Optional[threading.Thread] = None
        
        # 注册相关
        self.is_registering = False
        self.registering_person_id = -1
        self.captured_count = 0
        self.required_captures = 5
        
        # 识别相关
        self.is_recognizing = False
        
        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("人脸识别系统 - 课程设计")
        self.root.geometry("900x650")
        self.root.resizable(False, False)
        
        # 设置样式
        self.setup_styles()
        
        # 创建界面
        self.create_widgets()
        
        # 绑定关闭事件
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        print("[应用] 初始化完成")
    
    def setup_styles(self):
        """设置界面样式"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # 按钮样式
        style.configure('Primary.TButton', 
                       font=('Microsoft YaHei', 11, 'bold'),
                       padding=10)
        style.configure('Success.TButton',
                       font=('Microsoft YaHei', 10),
                       background='#2E8B57')
        style.configure('Danger.TButton',
                       font=('Microsoft YaHei', 10),
                       background='#DC143C')
        
        # 标签样式
        style.configure('Title.TLabel',
                       font=('Microsoft YaHei', 18, 'bold'),
                       foreground='#4682B4')
        style.configure('Subtitle.TLabel',
                       font=('Microsoft YaHei', 10),
                       foreground='#666666')
    
    def create_widgets(self):
        """创建界面组件"""
        # 主容器
        main_container = tk.Frame(self.root, bg='#F0F0F0')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # 左侧控制面板
        control_panel = self.create_control_panel(main_container)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        # 右侧内容区域
        content_area = tk.Frame(main_container, bg='#F0F0F0')
        content_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 创建标签页
        self.notebook = ttk.Notebook(content_area)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 注册页面
        self.register_frame = self.create_register_tab()
        self.notebook.add(self.register_frame, text="人脸注册")
        
        # 识别页面
        self.recognition_frame = self.create_recognition_tab()
        self.notebook.add(self.recognition_frame, text="人脸识别")
        
        # 欢迎页面
        welcome_frame = self.create_welcome_tab()
        self.notebook.add(welcome_frame, text="欢迎")
    
    def create_control_panel(self, parent) -> tk.Frame:
        """创建左侧控制面板"""
        panel = tk.Frame(parent, bg='#E8E8E8', width=150)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        panel.pack_propagate(False)
        
        # 标题
        title = tk.Label(panel, text="功能选择",
                        font=('Microsoft YaHei', 14, 'bold'),
                        bg='#E8E8E8', fg='#4682B4')
        title.pack(pady=20)
        
        # 分隔线
        tk.Frame(panel, height=2, bg='#4682B4').pack(fill=tk.X, padx=20)
        
        # 功能按钮
        buttons = [
            ("📋 人脸注册", lambda: self.switch_to_tab(0)),
            ("🔍 人脸识别", lambda: self.switch_to_tab(1)),
        ]
        
        for text, command in buttons:
            btn = tk.Button(panel, text=text,
                           font=('Microsoft YaHei', 11),
                           command=command,
                           bg='#4682B4', fg='white',
                           relief=tk.FLAT, pady=10,
                           cursor='hand2')
            btn.pack(fill=tk.X, padx=15, pady=5)
        
        # 底部信息
        info_frame = tk.Frame(panel, bg='#E8E8E8')
        info_frame.pack(side=tk.BOTTOM, pady=10)
        
        person_count = self.data_manager.get_person_count()
        info_label = tk.Label(info_frame,
                             text=f"已注册: {person_count} 人",
                             font=('Microsoft YaHei', 9),
                             bg='#E8E8E8', fg='#666666')
        info_label.pack()
        
        return panel
    
    def create_register_tab(self) -> tk.Frame:
        """创建注册页面"""
        frame = tk.Frame(self.root, bg='#F0F0F0')
        
        # 顶部信息栏
        header = tk.Frame(frame, bg='#4682B4', height=50)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        title = tk.Label(header, text="人脸注册",
                        font=('Microsoft YaHei', 16, 'bold'),
                        bg='#4682B4', fg='white')
        title.pack(pady=10)
        
        # 内容区域
        content = tk.Frame(frame, bg='#F0F0F0')
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # 左侧：摄像头
        camera_frame = tk.LabelFrame(content, text="摄像头预览",
                                    font=('Microsoft YaHei', 11),
                                    bg='white', padx=10, pady=10)
        camera_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.register_camera_label = tk.Label(camera_frame, bg='black')
        self.register_camera_label.pack()
        
        # 右侧：表单
        form_frame = tk.LabelFrame(content, text="注册信息",
                                   font=('Microsoft YaHei', 11),
                                   bg='white', padx=20, pady=20)
        form_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))
        form_frame.pack_propagate(False)
        
        # 姓名输入
        tk.Label(form_frame, text="姓  名:",
                font=('Microsoft YaHei', 11), bg='white').pack(anchor='w', pady=(10, 5))
        self.name_entry = tk.Entry(form_frame, font=('Microsoft YaHei', 12),
                                   width=20)
        self.name_entry.pack(fill=tk.X, pady=(0, 15))
        
        # 学号输入
        tk.Label(form_frame, text="学  号:",
                font=('Microsoft YaHei', 11), bg='white').pack(anchor='w', pady=(10, 5))
        self.student_id_entry = tk.Entry(form_frame, font=('Microsoft YaHei', 12),
                                         width=20)
        self.student_id_entry.pack(fill=tk.X, pady=(0, 15))
        
        # 照片计数
        self.photo_count_label = tk.Label(form_frame, text="0 / 5",
                                         font=('Microsoft YaHei', 20, 'bold'),
                                         bg='white', fg='#4682B4')
        self.photo_count_label.pack(pady=20)
        
        tk.Label(form_frame, text="请采集至少 5 张照片",
                font=('Microsoft YaHei', 9), bg='white', fg='#888888').pack()
        
        # 状态标签
        self.register_status_label = tk.Label(form_frame, text="请输入信息并点击\"开始注册\"",
                                             font=('Microsoft YaHei', 10),
                                             bg='white', fg='#666666')
        self.register_status_label.pack(pady=20)
        
        # 按钮
        btn_frame = tk.Frame(form_frame, bg='white')
        btn_frame.pack(pady=10)
        
        self.register_toggle_btn = tk.Button(btn_frame, text="开始注册",
                                             font=('Microsoft YaHei', 11, 'bold'),
                                             bg='#2E8B57', fg='white',
                                             command=self.toggle_register,
                                             width=12, height=2,
                                             relief=tk.FLAT, cursor='hand2')
        self.register_toggle_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_btn = tk.Button(btn_frame, text="保存信息",
                                  font=('Microsoft YaHei', 11, 'bold'),
                                  bg='#4682B4', fg='white',
                                  command=self.save_person,
                                  width=12, height=2,
                                  relief=tk.FLAT, cursor='hand2',
                                  state='disabled')
        self.save_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = tk.Button(btn_frame, text="清空",
                             font=('Microsoft YaHei', 11),
                             bg='#DC143C', fg='white',
                             command=self.clear_register_form,
                             width=8, height=2,
                             relief=tk.FLAT, cursor='hand2')
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        return frame
    
    def create_recognition_tab(self) -> tk.Frame:
        """创建识别页面"""
        frame = tk.Frame(self.root, bg='#F0F0F0')
        
        # 顶部信息栏
        header = tk.Frame(frame, bg='#4682B4', height=50)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        title = tk.Label(header, text="人脸识别",
                        font=('Microsoft YaHei', 16, 'bold'),
                        bg='#4682B4', fg='white')
        title.pack(pady=10)
        
        # 内容区域
        content = tk.Frame(frame, bg='#F0F0F0')
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # 左侧：摄像头
        camera_frame = tk.LabelFrame(content, text="实时识别",
                                     font=('Microsoft YaHei', 11),
                                     bg='white', padx=10, pady=10)
        camera_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.recognition_camera_label = tk.Label(camera_frame, bg='black')
        self.recognition_camera_label.pack()
        
        # 右侧：识别结果
        result_frame = tk.LabelFrame(content, text="识别结果",
                                    font=('Microsoft YaHei', 11),
                                    bg='white', padx=20, pady=20)
        result_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))
        result_frame.pack_propagate(False)
        
        # 状态
        tk.Label(result_frame, text="当前状态:",
                font=('Microsoft YaHei', 11), bg='white').pack(anchor='w')
        self.recognition_status_label = tk.Label(result_frame, text="未启动",
                                                 font=('Microsoft YaHei', 18, 'bold'),
                                                 bg='white', fg='#888888')
        self.recognition_status_label.pack(anchor='w', pady=(5, 20))
        
        # 识别结果展示
        result_display = tk.Frame(result_frame, bg='#F5F5F5', relief=tk.SUNKEN)
        result_display.pack(fill=tk.X, pady=10)
        
        tk.Label(result_display, text="识别到的人员",
                font=('Microsoft YaHei', 11, 'bold'),
                bg='#F5F5F5', fg='#4682B4').pack(pady=10)
        
        self.recognized_name_label = tk.Label(result_display, text="-",
                                              font=('Microsoft YaHei', 24, 'bold'),
                                              bg='#F5F5F5', fg='#2E8B57')
        self.recognized_name_label.pack(pady=5)
        
        self.recognized_id_label = tk.Label(result_display, text="(-)",
                                             font=('Microsoft YaHei', 14),
                                             bg='#F5F5F5', fg='#888888')
        self.recognized_id_label.pack(pady=(0, 10))
        
        # 统计信息
        stats_frame = tk.Frame(result_frame, bg='white')
        stats_frame.pack(fill=tk.X, pady=20)
        
        person_count = self.data_manager.get_person_count()
        self.total_persons_label = tk.Label(stats_frame, 
                                           text=f"已注册人数: {person_count}",
                                           font=('Microsoft YaHei', 10),
                                           bg='white', fg='#666666')
        self.total_persons_label.pack(anchor='w')
        
        # 开始/停止按钮
        self.recognition_toggle_btn = tk.Button(result_frame, text="开始识别",
                                                font=('Microsoft YaHei', 12, 'bold'),
                                                bg='#2E8B57', fg='white',
                                                command=self.toggle_recognition,
                                                width=15, height=2,
                                                relief=tk.FLAT, cursor='hand2')
        self.recognition_toggle_btn.pack(pady=20)
        
        return frame
    
    def create_welcome_tab(self) -> tk.Frame:
        """创建欢迎页面"""
        frame = tk.Frame(self.root, bg='#F0F0F0')
        
        # 欢迎内容
        welcome_frame = tk.Frame(frame, bg='#F0F0F0')
        welcome_frame.place(relx=0.5, rely=0.5, anchor='center')
        
        title = tk.Label(welcome_frame, text="欢迎使用人脸识别系统",
                        font=('Microsoft YaHei', 28, 'bold'),
                        bg='#F0F0F0', fg='#4682B4')
        title.pack(pady=20)
        
        subtitle = tk.Label(welcome_frame, text="请从左侧选择功能",
                           font=('Microsoft YaHei', 14),
                           bg='#F0F0F0', fg='#888888')
        subtitle.pack()
        
        version = tk.Label(welcome_frame, text="v1.0 - 课程设计项目",
                         font=('Microsoft YaHei', 10),
                         bg='#F0F0F0', fg='#AAAAAA')
        version.pack(pady=30)
        
        return frame
    
    def switch_to_tab(self, index: int):
        """切换到指定标签页"""
        self.notebook.select(index)
    
    def load_existing_data(self):
        """加载已有的人脸数据"""
        try:
            import face_recognition
            
            persons = self.data_manager.get_all_persons()
            if not persons:
                print("[应用] 没有已注册的人员数据")
                return
            
            print(f"[应用] 正在加载 {len(persons)} 个已注册人员...")
            
            all_encodings = []
            all_ids = []
            
            for person in persons:
                for face_path in person.face_paths:
                    if not face_path or not os.path.exists(face_path):
                        continue
                    
                    try:
                        # 加载图片
                        image = cv2.imread(face_path)
                        if image is None:
                            continue
                        
                        # 编码
                        encoding = self.face_recognizer.encode_face(image)
                        if encoding is not None:
                            all_encodings.append(encoding)
                            all_ids.append(person.id)
                    except Exception as e:
                        print(f"[应用] 加载图片失败: {face_path}, 错误: {e}")
            
            if all_encodings:
                self.face_recognizer.load_encodings(all_encodings, all_ids)
                print(f"[应用] 加载完成，共 {len(all_encodings)} 张人脸")
            else:
                print("[应用] 没有找到有效的人脸数据")
                
        except Exception as e:
            print(f"[应用] 加载数据失败: {e}")
    
    # ========== 注册功能 ==========
    
    def toggle_register(self):
        """切换注册状态"""
        if self.is_registering:
            self.stop_register()
        else:
            self.start_register()
    
    def start_register(self):
        """开始注册"""
        # 验证输入
        name = self.name_entry.get().strip()
        student_id = self.student_id_entry.get().strip()
        
        if not name:
            messagebox.showwarning("提示", "请输入姓名！")
            return
        
        if not student_id:
            messagebox.showwarning("提示", "请输入学号！")
            return
        
        # 检查学号是否已存在
        if self.data_manager.exists_by_student_id(student_id):
            if not messagebox.askyesno("确认", "学号已存在，是否覆盖？"):
                return
            # 删除旧的
            old_person = self.data_manager.get_person_by_student_id(student_id)
            if old_person:
                self.data_manager.remove_person(old_person.id)
        
        # 添加新人员
        person_id = self.data_manager.add_person(name, student_id)
        if person_id < 0:
            messagebox.showerror("错误", "注册失败！")
            return
        
        # 初始化注册状态
        self.registering_person_id = person_id
        self.captured_count = 0
        self.is_registering = True
        self.photo_count_label.config(text=f"0 / {self.required_captures}")
        self.register_status_label.config(text="正在采集，请保持正脸...")
        self.register_toggle_btn.config(text="停止注册", bg='#DC143C')
        self.save_btn.config(state='disabled')
        
        # 启动摄像头
        self.start_camera(self.register_camera_label, self.registering_callback)
        
        print(f"[注册] 开始注册: {name}, {student_id}")
    
    def stop_register(self):
        """停止注册"""
        self.is_registering = False
        self.register_status_label.config(text="已停止采集")
        self.register_toggle_btn.config(text="开始注册", bg='#2E8B57')
        
        if self.captured_count >= self.required_captures:
            self.save_btn.config(state='normal')
            self.register_status_label.config(text="采集完成，请点击\"保存信息\"")
    
    def save_person(self):
        """保存人员信息"""
        if self.captured_count < self.required_captures:
            messagebox.showwarning("提示", f"请至少采集 {self.required_captures} 张照片！")
            return
        
        self.stop_register()
        self.stop_camera()
        
        messagebox.showinfo("成功", "注册成功！")
        self.clear_register_form()
        
        # 重新加载数据
        self.load_existing_data()
    
    def clear_register_form(self):
        """清空注册表单"""
        self.stop_register()
        self.stop_camera()
        self.name_entry.delete(0, tk.END)
        self.student_id_entry.delete(0, tk.END)
        self.captured_count = 0
        self.photo_count_label.config(text=f"0 / {self.required_captures}")
        self.register_status_label.config(text="请输入信息并点击\"开始注册\"")
        self.register_toggle_btn.config(text="开始注册", bg='#2E8B57')
        self.save_btn.config(state='disabled')
        self.registering_person_id = -1
    
    def registering_callback(self, frame):
        """注册页面的摄像头回调"""
        if not self.is_registering or self.registering_person_id < 0:
            return frame
        
        # 检测人脸
        faces = self.face_detector.detect_faces(frame)
        
        if len(faces) > 0:
            # 绘制人脸框
            frame = self.face_detector.draw_faces(frame, faces)
            
            # 自动采集
            if self.captured_count < self.required_captures:
                self.captured_count += 1
                
                # 保存人脸图片
                face_path = self.data_manager.generate_face_path(
                    self.registering_person_id,
                    self.data_manager.get_next_face_index(self.registering_person_id)
                )
                
                # 裁剪人脸并保存
                face_location = faces[0]  # 取第一个人脸
                face_chip = self.face_detector.get_face_chip(frame, face_location)
                
                if face_chip is not None and face_chip.size > 0:
                    cv2.imwrite(face_path, face_chip)
                    self.data_manager.add_face_path(self.registering_person_id, face_path)
                    
                    # 更新显示
                    self.photo_count_label.config(
                        text=f"{self.captured_count} / {self.required_captures}"
                    )
                    
                    if self.captured_count >= self.required_captures:
                        self.stop_register()
                        self.save_btn.config(state='normal')
                        self.register_status_label.config(text="采集完成！")
                else:
                    self.captured_count -= 1
        
        return frame
    
    # ========== 识别功能 ==========
    
    def toggle_recognition(self):
        """切换识别状态"""
        if self.is_recognizing:
            self.stop_recognition()
        else:
            self.start_recognition()
    
    def start_recognition(self):
        """开始识别"""
        if self.face_recognizer.get_encoding_count() == 0:
            messagebox.showwarning("提示", "请先注册人脸信息！")
            return
        
        self.is_recognizing = True
        self.recognition_status_label.config(text="正在识别...", fg='#4682B4')
        self.recognition_toggle_btn.config(text="停止识别", bg='#DC143C')
        
        # 启动摄像头
        self.start_camera(self.recognition_camera_label, self.recognition_callback)
        
        print("[识别] 开始识别")
    
    def stop_recognition(self):
        """停止识别"""
        self.is_recognizing = False
        self.recognition_status_label.config(text="已停止", fg='#888888')
        self.recognition_toggle_btn.config(text="开始识别", bg='#2E8B57')
        self.recognized_name_label.config(text="-")
        self.recognized_id_label.config(text="(-)")
        
        print("[识别] 停止识别")
    
    def recognition_callback(self, frame):
        """识别页面的摄像头回调"""
        if not self.is_recognizing:
            return frame
        
        # 识别人脸
        results = self.face_recognizer.recognize_in_image(frame)
        
        # 更新状态
        if results:
            self.recognition_status_label.config(text="检测到人脸", fg='#2E8B57')
            
            # 取第一个识别结果
            face_location, person_id, distance = results[0]
            
            if person_id >= 0:
                name = self.data_manager.get_name_by_id(person_id)
                if name:
                    self.recognized_name_label.config(text=name)
                    self.recognized_id_label.config(text=f"({person_id})")
                    self.recognized_name_label.config(fg='#2E8B57')
                else:
                    self.recognized_name_label.config(text="Unknown")
                    self.recognized_name_label.config(fg='#DC143C')
            else:
                self.recognized_name_label.config(text="Unknown")
                self.recognized_id_label.config(text="(-)")
                self.recognized_name_label.config(fg='#DC143C')
            
            # 绘制结果
            names = []
            for _, pid, _ in results:
                if pid >= 0:
                    names.append(self.data_manager.get_name_by_id(pid) or "Unknown")
                else:
                    names.append("Unknown")
            
            frame = self.face_detector.draw_faces(frame, [r[0] for r in results], names)
        else:
            self.recognition_status_label.config(text="未检测到人脸", fg='#888888')
        
        return frame
    
    # ========== 摄像头功能 ==========
    
    def start_camera(self, display_label: tk.Label, callback: Callable):
        """启动摄像头"""
        if self.is_running:
            return
        
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("错误", "无法打开摄像头！")
                return
            
            self.is_running = True
            self.camera_callback = callback
            
            # 启动摄像头线程
            self.camera_thread = threading.Thread(target=self.camera_loop, args=(display_label,))
            self.camera_thread.daemon = True
            self.camera_thread.start()
            
            print("[摄像头] 启动成功")
            
        except Exception as e:
            messagebox.showerror("错误", f"摄像头启动失败: {e}")
            print(f"[摄像头] 启动失败: {e}")
    
    def stop_camera(self):
        """停止摄像头"""
        self.is_running = False
        
        if self.camera_thread:
            self.camera_thread.join(timeout=1)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        print("[摄像头] 已停止")
    
    def camera_loop(self, display_label: tk.Label):
        """摄像头循环"""
        while self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # 处理帧
            if self.camera_callback:
                frame = self.camera_callback(frame)
            
            # 显示
            self.display_frame(frame, display_label)
            
            time.sleep(0.03)  # 约 30 FPS
    
    def display_frame(self, frame, label: tk.Label):
        """在标签上显示帧"""
        if frame is None:
            return
        
        try:
            # 转换颜色空间 BGR -> RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # 调整大小以适应显示区域
            display_width = 400
            display_height = 300
            rgb_frame = cv2.resize(rgb_frame, (display_width, display_height))
            
            # 转换为 PhotoImage
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(pil_image)
            
            # 更新标签
            label.imgtk = photo
            label.config(image=photo)
            
        except Exception as e:
            print(f"[显示] 错误: {e}")
    
    # ========== 系统功能 ==========
    
    def on_closing(self):
        """窗口关闭事件"""
        self.stop_camera()
        self.root.quit()
        self.root.destroy()
    
    def run(self):
        """运行应用程序"""
        print("[应用] 启动主界面...")
        self.root.mainloop()


# 导入 os 用于路径检查
import os


# 主程序入口
if __name__ == "__main__":
    print("=" * 50)
    print("       人脸识别系统 - 课程设计")
    print("=" * 50)
    
    try:
        app = CameraApp()
        app.run()
    except Exception as e:
        print(f"[错误] 程序启动失败: {e}")
        import traceback
        traceback.print_exc()
