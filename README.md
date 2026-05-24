# 车辆单目视觉定位系统

基于 Flask、YOLO 和单目几何测距的车辆定位与安全预警系统，包含图像/视频/摄像头检测、距离估计、报警规则配置、历史记录查询和统计看板。

## 功能概览

- 图像、批量图像、视频流和摄像头实时检测
- 目标类别、置信度、横向距离和纵向距离估计
- YOLOPv2 车道/可行驶区域辅助感知
- 相机内参、模型阈值、车型物理高度和报警规则在线配置
- 检测日志、报警导出和统计可视化

## 环境要求

- Python 3.10+
- MySQL 8.x，或使用默认 SQLite 快速体验
- 可选：NVIDIA GPU + CUDA 环境，用于提升模型推理性能

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python init_db.py
python run.py
```

启动后访问：

```text
http://localhost:5000
```

默认管理员账号由 `.env` 控制，示例配置为：

```text
admin / admin123
```

公开部署或演示前请修改 `.env` 里的 `SECRET_KEY`、`DATABASE_URL` 和默认管理员密码。

## 数据库

推荐使用：

```powershell
python init_db.py
```

脚本会根据当前 ORM 模型创建表，并写入相机参数、车型高度、模型配置和报警规则等默认数据。

如果需要手动导入 MySQL，也可以执行：

```powershell
mysql -u root -p < database/init.sql
```

当前公开仓库不提交 `.env` 和本地 SQLite 数据库文件；数据库结构与默认业务数据保存在 `database/init.sql`，真实运行数据请在发布前确认不包含隐私或测试账号密码。

## 模型权重

仓库通过 Git LFS 管理 `.pt` 和 `.onnx` 权重文件。克隆项目后请确保已安装 Git LFS：

```powershell
git lfs install
git lfs pull
```

权重文件位于 `weights/` 目录，常用文件名如下：

```text
weights/YOLOv26best.pt
weights/yolopv2.onnx
weights/toy_car.pt
```

如果 LFS 下载失败，可运行 `download_yolopv2.py` 单独下载 YOLOPv2 ONNX 模型。

## 项目结构

```text
app.py                 Flask 应用工厂与启动入口
run.py                 服务启动脚本
init_db.py             数据库初始化/重置脚本
config.py              全局默认配置
core/                  检测、测距和可视化核心逻辑
database/              数据模型与数据库初始化 SQL
routes/                页面和接口路由
templates/             前端页面模板
static/                静态资源
weights/               模型配置文件与权重文件
```

## 开源发布提醒

- 不要提交 `.env`、虚拟环境、缓存、运行日志和用户上传文件。
- 论文、答辩材料和包含个人信息的文档不纳入公开仓库。
- 大模型权重通过 Git LFS 分发。
- 如果要公开真实数据库内容，请先脱敏检测日志、媒体路径和账号数据。
- 项目尚未指定开源许可证，发布前建议补充 `LICENSE` 文件。
