import os
import time

for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

from voyager import Voyager

MC_PORT = 36391          # ← 每次 Open to LAN 后改成最新端口
SERVER_PORT = 3000
CKPT_DIR = "ckpt/record_v1"

print("=" * 60)
print("PEI Real Recording Run")
print(f"mc_port = {MC_PORT}")
print("=" * 60)

voyager = Voyager(
    mc_port=MC_PORT,
    server_port=SERVER_PORT,
    openai_api_key="local_test",
    ckpt_dir=CKPT_DIR,
    use_mock_env=False,          # 强制真实环境
    max_iterations=8,            # 录屏先跑少一点
    env_wait_ticks=40,           # 给地图多一点加载时间
    env_request_timeout=120,     # 超时短一点，方便快速发现问题
    action_agent_task_max_retries=3,
    enable_regulation=True,
)

print("开始 learn() ...")
try:
    voyager.learn()
except Exception as e:
    print("出错:", type(e).__name__, e)
    raise