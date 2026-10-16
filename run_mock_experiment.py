"""
Run Phase 1 Experiment with Mock Environment + Qwen.
Copy your original Qwen config from run_learn.py here.
"""

from voyager import Voyager

# ============================================================
# TODO: Copy your Qwen configuration from run_learn.py here
# Example (replace with your actual config):
# ============================================================
voyager = Voyager(
    mc_port=40763,               # 游戏连接端口
    azure_login=None,             # 纯本地，不需要微软登录
    server_port=3000,
    openai_api_key="local_test",  # 随便填一个
    env_request_timeout=600,      # 防止本地推理慢导致超时
    ckpt_dir="ckpt/local_qwen_run", # 本地保存路径
    use_mock_env=True,
    max_iterations=30,
    action_agent_task_max_retries=2
)


print("=" * 60)
print("Phase 1 Mock Experiment Started")
print("LLM: Your Qwen Model")
print("Environment: MOCK (no Minecraft)")
print("=" * 60)

result = voyager.learn(reset_env=True)

print("\n" + "=" * 60)
print("Experiment Complete")
print(f"Completed tasks: {len(result['completed_tasks'])}")
print(f"Failed tasks: {len(result['failed_tasks'])}")
print(f"Skills learned: {len(result['skills'])}")
print("=" * 60)
print("\nNext: python analyze_phase1.py")