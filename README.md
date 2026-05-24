# 车辆单目视觉定位系统

一个基于 Flask、YOLO 和单目视觉测距的车辆定位与安全预警系统。系统支持图片、视频和摄像头输入，能够输出目标类别、置信度、横向距离、纵向距离，并提供检测记录、统计看板、报警规则和模型参数配置页面。

## 主要功能

- 图片、批量图片、视频和摄像头实时检测
- YOLO 目标检测与单目几何距离估计
- YOLOPv2 车道线/可行驶区域辅助感知
- 相机内参、模型置信度、车型高度和报警阈值配置
- 检测历史、报警导出和统计可视化
- MySQL 数据库存储，支持 SQLite 快速体验

## 环境要求

- Python 3.10 或更高版本
- Git 和 Git LFS
- MySQL 8.x，或使用 SQLite
- 可选：NVIDIA GPU + CUDA，用于提升模型推理速度

## 克隆项目

本项目包含 `.pt` 和 `.onnx` 模型权重，权重通过 Git LFS 管理。请先安装并启用 Git LFS：

```powershell
git lfs install
git clone https://github.com/wumengweiwei/Vehicle_Localization_System.git
cd Vehicle_Localization_System
git lfs pull
```

如果没有执行 `git lfs pull`，`weights/` 中的大模型可能只是指针文件，程序无法正常加载模型。

## 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果使用 GPU 推理，请根据自己的 CUDA 版本额外安装对应版本的 PyTorch。

## 配置环境变量

复制示例配置：

```powershell
copy .env.example .env
```

然后打开 `.env`，修改数据库连接、密钥和默认管理员密码。

MySQL 示例：

```text
DATABASE_URL=mysql+pymysql://root:123456@localhost:3306/vehicle_localization_db
```

SQLite 快速体验示例：

```text
DATABASE_URL=sqlite:///database/app.db
```

默认管理员账号由 `.env` 控制：

```text
DEFAULT_ADMIN_USERNAME=admin
DEFAULT_ADMIN_PASSWORD=admin123
```

公开部署或演示前请务必修改默认密码和 `SECRET_KEY`。

## 初始化数据库

推荐使用初始化脚本：

```powershell
python init_db.py
```

脚本会自动创建数据表，并写入相机参数、车型物理高度、模型配置和报警规则等默认数据。

如果需要手动导入 MySQL，也可以执行：

```powershell
mysql -u root -p < database/init.sql
```

## 启动系统

```powershell
python run.py
```

浏览器访问：

```text
http://localhost:5000
```

也可以直接运行：

```powershell
python app.py
```

## 模型权重

权重文件位于 `weights/` 目录，主要包括：

```text
weights/YOLOv26best.pt
weights/YOLOv11best.pt
weights/YOLOv8best.pt
weights/toy_car.pt
weights/yolopv2.onnx
```

如果 `yolopv2.onnx` 下载失败，可尝试运行：

```powershell
python download_yolopv2.py
```

## 项目结构

```text
app.py                 Flask 应用工厂
run.py                 启动脚本
init_db.py             数据库初始化脚本
config.py              默认配置
core/                  检测、测距、可视化核心逻辑
database/              数据模型与 SQL 初始化文件
routes/                页面路由和接口
templates/             HTML 模板
static/                静态资源
weights/               模型配置与权重文件
uploads/               运行时上传目录
```

## 注意事项

- `.env` 不会提交到仓库，请根据 `.env.example` 自行配置。
- `uploads/` 仅保留 `.gitkeep`，运行产生的图片和视频不会提交。
- 论文、答辩材料、个人文档和分析输出不包含在公开仓库中。
- 如果修改了模型文件，请使用 Git LFS 提交。

## 常见问题

### 模型加载失败

先确认权重是否完整下载：

```powershell
git lfs pull
```

如果文件大小明显很小，说明只下载到了 LFS 指针文件。

### 数据库连接失败

检查 `.env` 中的 `DATABASE_URL` 是否正确，MySQL 服务是否已启动，数据库账号密码是否可用。

### 想快速体验但没有 MySQL

在 `.env` 中使用 SQLite：

```text
DATABASE_URL=sqlite:///database/app.db
```

然后执行：

```powershell
python init_db.py
python run.py
```
