"""
一键安装脚本
自动安装正确的依赖包
"""

import subprocess
import sys


def run_command(cmd, description):
    """运行命令并显示结果"""
    print(f"\n{'='*50}")
    print(f"正在: {description}")
    print(f"{'='*50}")

    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True
    )

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)

    return result.returncode == 0


def main():
    print("=" * 50)
    print("  人脸识别系统 - 一键安装脚本")
    print("=" * 50)

    # 1. 卸载旧版本
    run_command(
        'pip uninstall opencv-python opencv-contrib-python -y 2>nul || echo "无需卸载"',
        "清理旧版本"
    )

    # 2. 安装新版本
    success = run_command(
        "pip install opencv-contrib-python numpy Pillow",
        "安装依赖包 (opencv-contrib-python, numpy, Pillow)"
    )

    if not success:
        print("\n❌ 安装失败！请检查网络连接。")
        input("\n按回车键退出...")
        return

    # 3. 验证安装
    print("\n" + "=" * 50)
    print("验证安装...")
    print("=" * 50)

    try:
        import cv2
        print(f"✅ OpenCV 版本: {cv2.__version__}")
        print(f"✅ face 模块: {'可用' if hasattr(cv2, 'face') else '不可用'}")

        if not hasattr(cv2, 'face'):
            print("\n⚠️ 警告: opencv-contrib-python 未正确安装！")
            print("请手动运行: pip install opencv-contrib-python")
        else:
            print("\n" + "=" * 50)
            print("  ✅ 安装成功！")
            print("=" * 50)
            print("\n运行程序: python main.py")

    except ImportError as e:
        print(f"❌ 导入失败: {e}")

    input("\n按回车键退出...")


if __name__ == "__main__":
    main()
