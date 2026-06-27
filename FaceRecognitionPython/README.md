# Python 人脸识别系统

基于 Python + OpenCV + face_recognition 的人脸识别系统，适合课程设计使用。

## 功能特性

- **人脸注册**：输入姓名学号，采集人脸照片（至少 5 张）
- **实时识别**：摄像头实时检测并识别人脸，框选并显示姓名
- **数据持久化**：使用 JSON 文件存储人员信息
- **图形界面**：使用 Tkinter 构建简洁美观的界面

## 技术栈

- **Python 3.8+**
- **OpenCV**：摄像头捕获和图像处理
- **face_recognition**：人脸检测和识别（基于 dlib）
- **Tkinter**：图形用户界面（Python 内置）

## 依赖安装

### 方法一：使用 pip（推荐）

```bash
# 创建虚拟环境（可选）
python -m venv venv
venv\Scripts\activate  # Windows
source vvenv/bin/activate  # Linux/Mac

# 安装依赖
pip install opencv-python
pip install face_recognition
pip install numpy
```

### 方法二：使用 requirements.txt

```bash
pip install -r requirements.txt
```

## 运行程序

```bash
python main.py
```

## 项目结构

```
FaceRecognitionPython/
├── main.py              # 主程序入口
├── face_detector.py     # 人脸检测模块
├── face_recognizer.py   # 人脸识别模块
├── data_manager.py      # 数据管理模块
├── gui.py               # 图形界面
├── requirements.txt     # 依赖列表
├── README.md            # 说明文档
└── data/
    ├── info.json        # 人员信息数据
    └── faces/           # 人脸图片存储
```

## 使用说明

### 1. 人脸注册
1. 在左侧输入姓名和学号
2. 点击"开始注册"按钮
3. 对准摄像头，确保面部清晰可见
4. 系统自动采集 5 张照片
5. 点击"保存信息"完成注册

### 2. 人脸识别
1. 点击"开始识别"按钮
2. 对准摄像头
3. 系统自动检测人脸并框选
4. 已注册人员会显示姓名
5. 未识别人员显示"Unknown"

## 注意事项

1. **首次运行**：需要联网下载 face_recognition 的模型文件（约 68MB）
2. **摄像头权限**：确保程序有权限访问摄像头
3. **光照条件**：建议在光线充足的环境下使用
4. **面部遮挡**：避免戴墨镜、口罩等遮挡面部的物品

## 技术原理

### 人脸检测
使用 `face_recognition` 库的 CNN 模型或 HOG 模型进行人脸检测。

### 人脸识别
使用 `face_recognition` 库的 128 维人脸嵌入向量进行比对：
1. 将人脸图像编码为 128 维向量
2. 计算待识别向量与注册向量的欧氏距离
3. 距离小于阈值则认为是同一人

## 常见问题

### Q: 安装 face_recognition 失败？
A: face_recognition 依赖 dlib，可能需要编译。如果安装失败，可以尝试：
```bash
pip install cmake
pip install dlib
pip install face_recognition
```

### Q: 摄像头无法打开？
A: 检查摄像头是否被其他程序占用，或尝试重启电脑。

### Q: 识别准确率低？
A: 可以采集更多照片（建议 10 张以上），保持光线均匀。

## 作者

课程设计项目

## 版本

v1.0
