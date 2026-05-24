"""
启动 Flask 应用服务器。

使用方法：
    python run.py              # 开发模式
    python run.py --prod       # 生产模式
"""

import sys
from app import create_app

if __name__ == '__main__':
    # 检查命令行参数
    config_name = 'development'
    
    if '--prod' in sys.argv:
        config_name = 'production'
    elif '--test' in sys.argv:
        config_name = 'testing'
    
    # 创建应用
    app = create_app(config_name)
    
    # 配置
    debug = config_name == 'development'
    host = '0.0.0.0'
    port = 5000
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║         车辆单目视觉定位系统 - Vehicle Localization           ║
╠══════════════════════════════════════════════════════════════╣
║  运行模式: {config_name.ljust(20)}                          ║
║  访问地址: http://localhost:{port}                            ║
║  调试模式: {'开启' if debug else '关闭'}                                          ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # 运行
    app.run(host=host, port=port, debug=debug)
