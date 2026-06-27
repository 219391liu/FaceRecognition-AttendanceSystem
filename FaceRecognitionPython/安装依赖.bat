@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

echo 正在安装依赖...
echo.

:: 先安装基础依赖
pip install opencv-python numpy Pillow

:: 尝试安装预编译的 dlib（避免编译）
echo 尝试安装预编译的 dlib...
pip install dlib-bin || pip install dlib

:: 最后安装 face_recognition
echo 安装 face_recognition...
pip install face_recognition

echo.
echo 安装完成！
pause
