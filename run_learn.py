import os

# 【核心修复】在代码最顶端，强制将所有可能的大小写代理环境变量全部从内存中抹去
for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

# 接下来才是你原本的代码
from voyager import Voyager

# 初始化 Voyager 
voyager = Voyager(
    mc_port=40763,               # 游戏连接端口
    azure_login=None,             # 纯本地，不需要微软登录
    server_port=3000,
    openai_api_key="local_test",  # 随便填一个
    env_request_timeout=600,      # 防止本地推理慢导致超时
    ckpt_dir="ckpt/local_qwen_run" # 本地保存路径
)

print("Voyager begin build skill library...")
voyager.learn()