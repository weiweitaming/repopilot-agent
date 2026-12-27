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
