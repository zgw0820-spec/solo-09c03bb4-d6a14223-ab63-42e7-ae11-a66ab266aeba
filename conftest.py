"""pytest 全局配置：在导入 app.main 之前把默认数据目录指到临时区，
避免模块级 app 初始化在仓库工作目录下生成 data/。"""

import os
import pathlib
import tempfile

os.environ.setdefault(
    "FED_DATA_DIR",
    str(pathlib.Path(tempfile.gettempdir()) / "fed-platform-test-data"))
