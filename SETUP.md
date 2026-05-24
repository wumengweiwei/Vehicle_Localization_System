# 车辆单目视觉定位系统 - 安装与使用指南

本文档介绍如何配置、安装和运行本系统。

## 1. 环境准备

确保您的电脑已安装：
- **Python 3.10+**
- **MySQL 8.0+**
- **Git** (可选)

## 2. 安装依赖

在项目根目录下打开终端（PowerShell 或 CMD），运行：

```bash
pip install -r requirements.txt
```

## 3. 数据库配置

### 3.1 配置数据库
复制环境变量示例文件：

```bash
copy .env.example .env
```

如果使用 MySQL，请先登录您的 MySQL：
```bash
mysql -u root -p
```

在 MySQL 中执行：
```sql
CREATE DATABASE vehicle_localization_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
exit;
```

### 3.2 配置连接信息 (.env)
打开 `.env`，修改 `DATABASE_URL`、`SECRET_KEY` 和默认管理员密码。

如果暂时没有 MySQL，可以在 `.env` 中使用 SQLite 配置：

```text
DATABASE_URL=sqlite:///database/app.db
```

## 4. 初始化系统

运行初始化脚本，这会创建数据库表并写入默认配置（相机参数等）：

```bash
python init_db.py
```

如果成功，您会看到已创建的数据表列表。

## 5. 启动系统

运行启动脚本：

```bash
python run.py
```

启动后，访问浏览器：
http://localhost:5000

## 6. 系统设置（动态配置）

本系统支持在**不重启**的情况下动态调整业务参数。您可以通过页面配置，也可以直接修改数据库表：

| 表 | 用途 |
| --- | --- |
| `camera_intrinsics` | 相机内参与安装高度 |
| `system_config` | 模型路径、置信度和 YOLOPv2 开关 |
| `vehicle_classes` | 车型物理高度 |
| `alert_rules` | TTC 和安全距离阈值 |

修改后，下一次检测请求会自动应用新参数。
