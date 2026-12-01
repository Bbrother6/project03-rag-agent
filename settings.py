"""配置加载：把 .env 里的变量读进 os.environ

为什么要单独一个文件：
agent.py 和 api.py 都要读环境变量。如果各自 load_dotenv()，
执行顺序不同会导致「有的模块读到了、有的没读到」。
统一在这里加载一次，两个模块 import 它即可。
"""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent

# 已存在的环境变量优先（.env 不覆盖真实环境变量）
load_dotenv(BASE_DIR / ".env", override=False)
