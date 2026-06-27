"""
图形界面 - 轻量版
使用纯 OpenCV，无需 dlib
"""

import cv2
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from PIL import Image, ImageTk
import threading
import time
import os
import sys

# 直接使用轻量版，避免 face_recognition 问题
from face_recognizer_lite import FaceRecognizer
from face_detector_lite import FaceDetector
USE_LITE = True
print("使用轻量版 (纯 OpenCV，无需 dlib)")


class CameraPreview:
    """摄像头预览类"""

    def __init__(self, camera_index=0):
        self.cap = None
        self.camera_index = camera_index
        self.frame = None
        self.running = False

    def start(self):
        """启动摄像头"""
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_index)
            # 设置分辨率
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            self.cap.open(self.camera_index)

        self.running = True
        return self.cap.isOpened()

    def read(self):
        """读取一帧"""
        if self.cap is None or not self.running:
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def stop(self):
        """停止摄像头"""
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __del__(self):
        self.stop()


class FaceRecognitionGUI:
    """人脸识别系统图形界面"""

    WINDOW_WIDTH = 1000
    WINDOW_HEIGHT = 650
    BG_COLOR = "#f0f2f5"
    PRIMARY_COLOR = "#1a73e8"
    SUCCESS_COLOR = "#34a853"
    WARNING_COLOR = "#fbbc04"
    DANGER_COLOR = "#ea4335"

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("人脸识别系统 v2.0")
        self.root.geometry(f"{self.WINDOW_WIDTH}x{self.WINDOW_HEIGHT}")
        self.root.configure(bg=self.BG_COLOR)
        self.root.resizable(False, False)

        # 初始化组件
        self.camera = CameraPreview(0)
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()

        # 状态变量
        self.is_registering = False
        self.is_recognizing = False
        self.register_frames = []
        self.register_name = ""
        self.register_id = ""
        self.current_frame = None
        self.capture_timer = None
        self.photo = None

        # 创建界面
        self._create_widgets()

        # 启动摄像头预览
        self._start_preview()

        # 绑定关闭事件
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _create_widgets(self):
        """创建界面组件"""
        # 标题栏
        title_frame = tk.Frame(self.root, bg=self.PRIMARY_COLOR, height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)

        title_label = tk.Label(
            title_frame,
            text="🖥️  人脸识别系统",
            font=("Microsoft YaHei", 20, "bold"),
            fg="white",
            bg=self.PRIMARY_COLOR
        )
        title_label.pack(pady=15)

        # 主容器
        main_container = tk.Frame(self.root, bg=self.BG_COLOR)
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # 左侧：视频预览
        left_frame = tk.Frame(main_container, bg="white", bd=2, relief=tk.RIDGE)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 视频标签
        self.video_label = tk.Label(left_frame, bg="black", text="摄像头加载中...")
        self.video_label.pack(padx=5, pady=5)

        # 状态栏
        self.status_label = tk.Label(
            left_frame,
            text="状态: 等待操作",
            font=("Microsoft YaHei", 10),
            bg="#e8eaed",
            fg="#5f6368",
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X, padx=5, pady=(0, 5))

        # 右侧：控制面板
        right_frame = tk.Frame(main_container, bg=self.BG_COLOR, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(20, 0))
        right_frame.pack_propagate(False)

        # 注册区域
        reg_frame = tk.LabelFrame(
            right_frame,
            text="📝 人脸注册",
            font=("Microsoft YaHei", 12, "bold"),
            bg=self.BG_COLOR,
            padx=10,
            pady=10
        )
        reg_frame.pack(fill=tk.X, pady=(0, 15))

        # 姓名输入
        tk.Label(reg_frame, text="姓名:", bg=self.BG_COLOR, font=("Microsoft YaHei", 10)).grid(
            row=0, column=0, sticky=tk.W, pady=5
        )
        self.name_entry = tk.Entry(reg_frame, width=20, font=("Microsoft YaHei", 11))
        self.name_entry.grid(row=0, column=1, pady=5, padx=5)

        # 学号输入
        tk.Label(reg_frame, text="学号:", bg=self.BG_COLOR, font=("Microsoft YaHei", 10)).grid(
            row=1, column=0, sticky=tk.W, pady=5
        )
        self.id_entry = tk.Entry(reg_frame, width=20, font=("Microsoft YaHei", 11))
        self.id_entry.grid(row=1, column=1, pady=5, padx=5)

        # 注册按钮
        self.register_btn = tk.Button(
            reg_frame,
            text="📷 开始注册",
            command=self._toggle_register,
            font=("Microsoft YaHei", 11),
            bg=self.PRIMARY_COLOR,
            fg="white",
            cursor="hand2",
            padx=15,
            pady=5
        )
        self.register_btn.grid(row=2, column=0, columnspan=2, pady=10)

        # 识别区域
        rec_frame = tk.LabelFrame(
            right_frame,
            text="🔍 人脸识别",
            font=("Microsoft YaHei", 12, "bold"),
            bg=self.BG_COLOR,
            padx=10,
            pady=10
        )
        rec_frame.pack(fill=tk.X, pady=(0, 15))

        self.recognize_btn = tk.Button(
            rec_frame,
            text="🔎 开始识别",
            command=self._toggle_recognize,
            font=("Microsoft YaHei", 11),
            bg=self.SUCCESS_COLOR,
            fg="white",
            cursor="hand2",
            padx=15,
            pady=5
        )
        self.recognize_btn.pack(pady=5)

        # 统计区域
        stats_frame = tk.LabelFrame(
            right_frame,
            text="📊 统计信息",
            font=("Microsoft YaHei", 12, "bold"),
            bg=self.BG_COLOR,
            padx=10,
            pady=10
        )
        stats_frame.pack(fill=tk.X, pady=(0, 15))

        self.stats_label = tk.Label(
            stats_frame,
            text=f"已注册人数: {self.recognizer.get_user_count()}",
            font=("Microsoft YaHei", 10),
            bg=self.BG_COLOR,
            anchor=tk.W
        )
        self.stats_label.pack(anchor=tk.W)

        # 刷新按钮
        refresh_btn = tk.Button(
            stats_frame,
            text="🔄 刷新统计",
            command=self._refresh_stats,
            font=("Microsoft YaHei", 10),
            cursor="hand2",
            padx=10
        )
        refresh_btn.pack(pady=5)

        # 说明区域
        info_frame = tk.LabelFrame(
            right_frame,
            text="ℹ️ 使用说明",
            font=("Microsoft YaHei", 12, "bold"),
            bg=self.BG_COLOR,
            padx=10,
            pady=10
        )
        info_frame.pack(fill=tk.X)

        info_text = """1. 输入姓名和学号
2. 点击"开始注册"
3. 对准摄像头采集5张照片
4. 系统自动保存

识别时点击"开始识别"
对准摄像头即可自动识别"""
        info_label = tk.Label(
            info_frame,
            text=info_text,
            font=("Microsoft YaHei", 9),
            bg=self.BG_COLOR,
            justify=tk.LEFT,
            anchor=tk.W
        )
        info_label.pack(anchor=tk.W)

    def _start_preview(self):
        """启动摄像头预览"""
        if self.camera.start():
            self._update_preview()
        else:
            messagebox.showerror("错误", "无法打开摄像头！")
            self.status_label.config(text="状态: 摄像头未连接")

    def _update_preview(self):
        """更新视频预览"""
        if not self.camera.running:
            return

        frame = self.camera.read()
        if frame is None:
            self.root.after(30, self._update_preview)
            return

        self.current_frame = frame.copy()

        # 如果正在识别，绘制识别结果
        if self.is_recognizing:
            frame = self._process_recognition(frame)

        # 如果正在注册，采集人脸
        if self.is_registering:
            frame = self._process_registration(frame)

        # 转换颜色空间并显示
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.video_label.config(image=self.photo, text="")

        self.root.after(30, self._update_preview)

    def _process_registration(self, frame):
        """处理注册时的画面"""
        faces = self.detector.detect_faces(frame)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            # 绘制绿色框
            self.detector.draw_face_box(frame, x, y, w, h, "请保持不动", (0, 255, 0))

            # 采集人脸
            if len(self.register_frames) < 5:
                self.register_btn.config(text=f"📷 采集中 ({len(self.register_frames)}/5)")
        else:
            self.detector.draw_face_box(frame, 0, 0, 100, 100, "未检测到人脸", (0, 0, 255))

        return frame

    def _process_recognition(self, frame):
        """处理识别时的画面"""
        faces = self.detector.detect_faces(frame)

        if len(faces) == 0:
            return frame

        for (x, y, w, h) in faces:
            # 裁剪人脸进行识别
            face = frame[y:y+h, x:x+w]
            name, user_id, confidence = self.recognizer.recognize(face)

            if name:
                label = f"{name} ({confidence:.1f}%)"
                color = (0, 255, 0)
            else:
                label = "未知"
                color = (0, 0, 255)

            self.detector.draw_face_box(frame, x, y, w, h, label, color)

        return frame

    def _toggle_register(self):
        """切换注册状态"""
        if self.is_registering:
            self._stop_register()
        else:
            self._start_register()

    def _start_register(self):
        """开始注册"""
        name = self.name_entry.get().strip()
        user_id = self.id_entry.get().strip()

        if not name or not user_id:
            messagebox.showwarning("警告", "请输入姓名和学号！")
            return

        self.register_name = name
        self.register_id = user_id
        self.register_frames = []
        self.is_registering = True

        self.register_btn.config(text="⏹ 停止注册", bg=self.DANGER_COLOR)
        self.status_label.config(text=f"状态: 正在注册 {name}，请对准摄像头...")
        self.status_label.config(fg=self.DANGER_COLOR)

        # 开始定时采集
        self._capture_face()

    def _capture_face(self):
        """定时采集人脸"""
        if not self.is_registering:
            return

        if len(self.register_frames) < 5:
            # 检测人脸
            if self.current_frame is not None:
                faces = self.detector.detect_faces(self.current_frame)
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face = self.current_frame[y:y+h, x:x+w].copy()
                    self.register_frames.append(face)
                    self.register_btn.config(text=f"📷 采集中 ({len(self.register_frames)}/5)")

            # 继续采集
            self.capture_timer = self.root.after(500, self._capture_face)
        else:
            # 采集完成，保存
            self._save_registration()

    def _save_registration(self):
        """保存注册信息"""
        success = self.recognizer.register_user(
            self.register_name,
            self.register_id,
            self.register_frames
        )

        if success:
            messagebox.showinfo("成功", f"用户 {self.register_name} 注册成功！\n已采集 {len(self.register_frames)} 张照片")
            self.name_entry.delete(0, tk.END)
            self.id_entry.delete(0, tk.END)

        self._stop_register()
        self._refresh_stats()

    def _stop_register(self):
        """停止注册"""
        self.is_registering = False
        if self.capture_timer:
            self.root.after_cancel(self.capture_timer)
            self.capture_timer = None

        self.register_btn.config(text="📷 开始注册", bg=self.PRIMARY_COLOR)
        self.status_label.config(text="状态: 等待操作")
        self.status_label.config(fg="#5f6368")

    def _toggle_recognize(self):
        """切换识别状态"""
        if self.is_recognizing:
            self.is_recognizing = False
            self.recognize_btn.config(text="🔎 开始识别", bg=self.SUCCESS_COLOR)
            self.status_label.config(text="状态: 识别已停止")
            self.status_label.config(fg="#5f6368")
        else:
            if self.recognizer.get_user_count() == 0:
                messagebox.showwarning("警告", "请先注册人脸！")
                return

            self.is_recognizing = True
            self.recognize_btn.config(text="⏹ 停止识别", bg=self.DANGER_COLOR)
            self.status_label.config(text="状态: 正在识别，请对准摄像头...")
            self.status_label.config(fg=self.SUCCESS_COLOR)

    def _refresh_stats(self):
        """刷新统计数据"""
        count = self.recognizer.get_user_count()
        self.stats_label.config(text=f"已注册人数: {count}")

    def _on_closing(self):
        """关闭窗口"""
        self.camera.stop()
        self.root.destroy()

    def run(self):
        """运行程序"""
        self.root.mainloop()


def main():
    """主函数"""
    try:
        app = FaceRecognitionGUI()
        app.run()
    except Exception as e:
        messagebox.showerror("错误", f"程序启动失败:\n{str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
