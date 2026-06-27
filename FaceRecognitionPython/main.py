"""
人脸识别系统 - 主程序入口
使用纯 OpenCV 版本，避免 dlib 依赖问题
"""

import sys
import os

# 确保当前目录是脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
sys.path.insert(0, script_dir)

try:
    from gui_lite import FaceRecognitionGUI
    print("=" * 50)
    print("使用版本: OpenCV")
    print("工作目录:", script_dir)
    print("=" * 50)
except ImportError as e:
    print(f"导入失败: {e}")
    print("\n请确保已安装必要的依赖：")
    print("  py -m pip install opencv-contrib-python numpy Pillow")
    input("\n按回车键退出...")
    sys.exit(1)


def main():
    """启动应用程序"""
    try:
        app = FaceRecognitionGUI()
        app.run()
    except KeyboardInterrupt:
        print("\n程序已退出")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
        input("\n按回车键退出...")
        sys.exit(1)


if __name__ == "__main__":
    main()
