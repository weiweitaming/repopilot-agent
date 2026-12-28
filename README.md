# RepoPilot Agent

用 LangGraph 和本地网页评估 GitHub 项目在指定设备上的复现路径。输入仓库、版本和目标，查看需要哪些依赖和产物、哪些阶段可以跳过，以及下一步应核对什么。

**配套项目 · [RepoPilot Skill](https://github.com/weiweitaming/repopilot-skill)**  
希望在 Codex 对话里直接阅读源码或解读已有报告时，可以使用 Skill。两个项目共享静态判定规则和报告摘要工具。

## 适合什么任务

- 追踪 README 示例、入口脚本和配置，识别启动时的必要依赖。
- 按设备核对 CUDA、MPS、解释器和已有产物。远程设备只使用导入的快照。
- 对照本机和服务器的保留阶段与跳过阶段，根据文件和行号复核结论。
- 证据不足时暂停等待补充，保存任务状态并支持恢复。

## 本地启动

准备 macOS 或 Linux、Git 和 Python 3.11 以上版本。以下命令从新目录开始。

```bash
git clone https://github.com/weiweitaming/repopilot-agent.git
cd repopilot-agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m repopilot.app
```

打开 [本地页面](http://127.0.0.1:8002) 或 [API 文档](http://127.0.0.1:8002/docs)。基础静态检查可独立运行，已配置本机 Ollama 时可启用模型辅助选择入口。请在可信的 RepoPilot 工作目录运行，避免从目标仓库导入模块。

## 示例一 · 离线对比四种复现条件

在仓库根目录先安装测试依赖。安装完成后，样例可离线扫描本地代码、识别阶段依赖并检查占位文件，无需 GPU 或真实模型权重。

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
PYTHONPATH=. .venv/bin/python -B tests/test_static_path.py | .venv/bin/python -c '
import json, sys
for name, report in json.load(sys.stdin).items():
    device = report["devices"][0]
    print(name, device["static_verdict"], "跳过阶段", device["skipped_stages"])
'
```

| 样例 | 静态结果 | 原因 |
|---|---|---|
| `cuda` | 可进入验证 | 模拟设备支持 CUDA，输入与必要条件已有证据 |
| `mps` | 当前路径阻塞 | 换成仅支持 MPS 的设备，[runner.py 第 10 行](tests/fixtures/static_path/source/runner.py#L10) 仍强制调用 `model.cuda()` |
| `unknown_weight` | 待确认 | 同一个推理入口有权重文件，但缺少兼容性依据 |
| `training_pruned` | 可进入验证 | 改选 [predict.py 路径](tests/fixtures/static_path/source/README.md#L7)，已有经核验的训练产物，跳过生成它的训练阶段 |

最后一行的 `command:README.md:2` 对应[训练命令](tests/fixtures/static_path/source/README.md#L2)。跳过训练只适用于当前设备和该条路径，样例没有实际加载权重。

## 示例二 · 在网页里检查 VideoMAE 预训练

打开本地页面，填入以下内容，勾选“刷新本机检测”和“仅评估单进程入口”。若出现入口选择，选择 `run_mae_pretraining.py`。

| 输入项 | 示例值 |
|---|---|
| 仓库 | `https://github.com/MCG-NJU/VideoMAE` |
| 分支或提交 | `14ef8d856287c94ef1f985fe30f958eb4ec2c55d` |
| 目标描述 | 我想训练一个用掩码重建视频的自监督预训练模型 |

**如何核对结果**　[预训练入口第 94 行](https://github.com/MCG-NJU/VideoMAE/blob/14ef8d856287c94ef1f985fe30f958eb4ec2c55d/run_mae_pretraining.py#L94) 默认使用 CUDA。若本机快照显示 CUDA 不可用，这条默认路径会阻塞。请同时核对选中的脚本，分类微调对应另一条路径。

## 如何理解结果

| 静态结论 | 含义 |
|---|---|
| 可进入验证 | 已核对的必要条件有证据支持 |
| 当前路径阻塞 | 已知必要条件不满足，结论仅限所选版本、设备和路径 |
| 待确认 | 缺少关键证据，或需要选择入口和配置 |

静态分析不执行目标仓库、不安装其依赖、不下载模型权重。启动、产物加载与目标结果需另行验证。自动探索有文件和调用预算，可能遗漏非标准入口。请核对报告中的具体证据。

## 测试与文档

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q tests/test_static_path.py
.venv/bin/python -m pytest -q tests
```

[完整使用手册](repopilot/README.md) · [离线样例](tests/fixtures/static_path/source/README.md) · [四份示例报告](repopilot/examples/static-path.json)

[Skill 源模板](repopilot/skill_src/repopilot/SKILL.md)与共享脚本通过 `python3 -I -S -B repopilot/build_skill.py ./dist/skills` 组装为独立目录。下载即用的版本见 [RepoPilot Skill](https://github.com/weiweitaming/repopilot-skill)。
