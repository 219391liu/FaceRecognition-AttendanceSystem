"""
测试脚本 - 检查各模块是否正常工作
"""

import os
import sys

print("=" * 50)
print("模块测试")
print("=" * 50)

# 1. 测试 OpenCV
print("\n[1] 测试 OpenCV...")
try:
    import cv2
    print(f"    OpenCV 版本: {cv2.__version__}")
    print(f"    face 模块: {'可用' if hasattr(cv2, 'face') else '不可用'}")
    print("    ✅ OpenCV OK")
except Exception as e:
    print(f"    ❌ OpenCV 错误: {e}")

# 2. 测试 Haar 级联
print("\n[2] 测试 Haar 级联分类器...")
try:
    import cv2
    import os
    
    # 使用本地文件
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_path = os.path.join(script_dir, 'haarcascades', 'haarcascade_frontalface_default.xml')
    
    print(f"    本地路径: {local_path}")
    print(f"    文件存在: {os.path.exists(local_path)}")
    
    if os.path.exists(local_path):
        cascade = cv2.CascadeClassifier(local_path)
        print(f"    加载成功: {not cascade.empty()}")
        if not cascade.empty():
            print("    ✅ Haar 级联 OK")
        else:
            print("    ❌ 加载为空")
    else:
        print("    ❌ 文件不存在")
except Exception as e:
    print(f"    ❌ 错误: {e}")

# 3. 测试摄像头
print("\n[3] 测试摄像头...")
try:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"    读取成功! 画面尺寸: {frame.shape}")
            print("    ✅ 摄像头 OK")
        else:
            print("    ❌ 无法读取画面")
    else:
        print("    ❌ 无法打开摄像头")
    cap.release()
except Exception as e:
    print(f"    ❌ 错误: {e}")

# 4. 测试 Tkinter
print("\n[4] 测试 Tkinter...")
try:
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    print("    Tkinter 版本:", root.call("info", "patchlevel"))
    root.destroy()
    print("    ✅ Tkinter OK")
except Exception as e:
    print(f"    ❌ 错误: {e}")

# 5. 测试 Pillow
print("\n[5] 测试 Pillow...")
try:
    from PIL import Image, ImageTk
    import numpy as np
    import tkinter as tk
    
    root = tk.Tk()
    root.withdraw()
    
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    photo = ImageTk.PhotoImage(pil_img)
    root.destroy()
    print("    ✅ Pillow OK")
except Exception as e:
    print(f"    ❌ 错误: {e}")

# 6. 测试 LBPH 识别器
print("\n[6] 测试 LBPH 人脸识别器...")
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    print("    ✅ LBPH OK")
except Exception as e:
    print(f"    ❌ 错误: {e}")

print("\n" + "=" * 50)
print("测试完成!")
print("=" * 50)
input("\n按回车键退出...")
