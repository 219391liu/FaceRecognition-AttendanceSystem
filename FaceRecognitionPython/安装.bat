@echo off
chcp 65001 >nul
title 人脸识别系统 - 安装程序

echo ========================================
echo   人脸识别系统 - 一键安装
echo ========================================
echo.

cd /d "%~dp0"

echo [1/4] 清理旧版本...
py -m pip uninstall opencv-python opencv-contrib-python -y >nul 2>&1

echo [2/4] 安装 opencv-contrib-python...
py -m pip install opencv-contrib-python

echo [3/4] 安装 numpy...
py -m pip install numpy

echo [4/4] 安装 Pillow...
py -m pip install Pillow

echo.
echo ========================================
echo   验证安装...
echo ========================================

py -c "import cv2; print('OpenCV 版本:', cv2.__version__)"
py -c "import cv2; print('face 模块:', '可用' if hasattr(cv2, 'face') else '不可用')"
py -c "import numpy; print('numpy 版本:', numpy.__version__)"
py -c "import PIL; print('Pillow 版本:', PIL.__version__)"

echo.
echo ========================================
echo   安装完成！
echo ========================================
echo.
echo 运行程序: py main.py
echo.
pause
