"""数据库初始化脚本。

运行方式：
    python init_db.py
    python init_db.py --reset
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file(PROJECT_ROOT / ".env")

from app import create_app
from database.db import db


def _database_url() -> str:
    default_db = (PROJECT_ROOT / "database" / "app.db").as_posix()
    return os.environ.get("DATABASE_URL", f"sqlite:///{default_db}")


def _create_mysql_database_if_needed() -> None:
    db_url = _database_url()
    if not db_url.startswith("mysql"):
        return

    try:
        import pymysql
    except ImportError:
        print("[警告] 未安装 pymysql，跳过 MySQL 数据库自动创建。")
        return

    url = urlparse(db_url)
    db_name = url.path.lstrip("/")
    if not db_name:
        print("[警告] DATABASE_URL 中没有数据库名，跳过自动创建。")
        return

    print("正在检查 MySQL 数据库是否存在...")
    conn = pymysql.connect(
        host=url.hostname or "localhost",
        port=url.port or 3306,
        user=url.username,
        password=url.password,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        conn.commit()
        print(f"数据库 `{db_name}` 已就绪。")
    finally:
        conn.close()


def init_database() -> None:
    """创建表结构并写入系统默认数据。"""
    _create_mysql_database_if_needed()

    app = create_app("development")
    with app.app_context():
        db.create_all()
        table_names = sorted(db.metadata.tables.keys())
        print("数据库初始化完成，已包含以下表：")
        for table_name in table_names:
            print(f"  - {table_name}")


def reset_database() -> None:
    """重置数据库：删除所有表并重新初始化。"""
    _create_mysql_database_if_needed()
    app = create_app("development")

    with app.app_context():
        confirm = input("警告：此操作将删除所有数据！确认重置？(yes/no): ")
        if confirm.lower() != "yes":
            print("操作已取消。")
            return

        print("正在删除所有表...")
        db.drop_all()
        db.session.commit()

    init_database()
    print("数据库重置完成。")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reset":
        reset_database()
    else:
        init_database()
