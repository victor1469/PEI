#!/usr/bin/env python3
"""快速修复 Voyager 的两个问题"""

import os

# 修复 1: 添加 csv import
voyager_py = "/home/newtempadmin/Voyager/voyager/voyager.py"

with open(voyager_py, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已有 csv import
if 'import csv' not in content:
    # 在第一个 import 后添加
    lines = content.split('\n')
    insert_idx = 0
    for i, line in enumerate(lines):
        if line.startswith('import ') or line.startswith('from '):
            insert_idx = i + 1
        else:
            break
    
    lines.insert(insert_idx, 'import csv')
    content = '\n'.join(lines)
    
    with open(voyager_py, 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已添加 'import csv' 到 voyager.py")
else:
    print("✅ voyager.py 已有 'import csv'")

# 修复 2: 检查 mock_env.py
mock_env_py = "/home/newtempadmin/Voyager/voyager/env/mock_env.py"

if os.path.exists(mock_env_py):
    with open(mock_env_py, 'r', encoding='utf-8') as f:
        mock_content = f.read()
    
    if '_get_mock_status' not in mock_content:
        print("⚠️  mock_env.py 需要手动更新，请参考上面的代码")
    else:
        print("✅ mock_env.py 已有正确的状态格式")
else:
    print("⚠️  mock_env.py 不存在，请检查路径")

print("\n修复完成！现在可以重新运行：")
print("python run_phase3_experiment.py --mode with_regulation --iterations 60 --mock --ckpt-dir ckpt_phase3")
