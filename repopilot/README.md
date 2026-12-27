# RepoPilot Agent 使用手册

[项目主页](../README.md) · [RepoPilot Skill](https://github.com/weiweitaming/repopilot-skill)

RepoPilot 分析公开 GitHub 仓库在现有设备上的复现可行性。工作流固定源代码 commit，识别复现入口和阶段依赖，核对本机已有产物与设备环境，再生成有证据的评估报告。

## 项目路线

**Agent 优先，Skill 产品化。** 先用独立 Agent 在真实任务中验证能力，再把成熟能力封装为可复用的 Skill。这套路线也适用于后续 AI 应用项目。

1. **开发 Agent。** 实现任务规划、决策、工具调用、状态管理和异常处理，让工作流能够独立运行和展示。
2. **评测与迭代。** 建立包含真实任务、预期结果和失败案例的评测集，用量化指标定位问题并验证改进。
3. **沉淀核心能力。** 提取成熟的提示词、工作流、工具、领域知识和决策规则，保持业务逻辑与模型、运行框架及 Agent 控制层解耦。
4. **移植为 Skill。** 复用核心逻辑和同一套评测集，借助 Codex、Claude Code 等宿主的模型与工具能力，并重新评测交付效果。
5. **验证需求。** 通过 GitHub 开源传播并收集真实使用反馈，再据此决定是否探索 MCP、独立 Agent 或 SaaS 形态。

独立 Agent 用于研发、效果验证、独立执行和求职展示。Skill 用于轻量交付、安装、复用和开源传播。两种形态共享核心能力、数据契约和评测体系。

### RepoPilot 当前阶段

V1.0 已具备可运行的 Agent、设备探针、持久化工作流和本地界面。当前处于**真实任务评测与迭代**阶段。评测以固定 commit、明确的复现目标和设备快照为输入，人工核对复现入口、阶段依赖、资源判断与证据定位，并记录无效追问、用时和失败原因。把发现的问题变成可复现的回归用例。

真实样本上的核心判断和证据输出稳定、失败场景可复现、关键能力可脱离 LangGraph 和 FastAPI 单独调用后，再进入 Skill 封装。Skill 版用同一批任务复测，保留与独立 Agent 可对照的结果。

### 可靠性评测与阶段收尾

每轮先固定目标、提交、设备与判分依据，再跑静态分析。按任务分别记录入口、依赖、设备和资源判断，不能用入口命中代替复现成功。

| 等级 | 判定依据 |
|---|---|
| L3 自主决策 | 有可核对的证据，自动作出正确决定 |
| L2 辅助决策 | 给出包含正确路径的候选、区分依据和必要的确认问题 |
| L1 问题诊断 | 定位证据缺口，提出用户可执行的核验步骤 |
| L0 错误决策 | 误选、错误放行、漏报已知阻塞或编造证据 |

证据不足以判级的任务单列。错误推荐、自动误选和不必要的追问分别统计。模拟人工确认只用于验证后续流程。开发回归和新仓库盲测分别报告。

每轮以评测、失败归因、必要修复、回归和结果记录为一个完整周期。优先修复会误导用户的通用缺陷，先保留失败用例。特定仓库的非标准结构、缺失资料和未验证路线记录为适用范围。完成回归并披露剩余风险后结束该轮，后续依据真实需求或新的通用失败证据立项。

## 启动

在 `repopilot-agent` 目录使用现有虚拟环境。

```bash
.venv/bin/python -m repopilot.app
```

界面地址为 [127.0.0.1:8002](http://127.0.0.1:8002)。Swagger 位于 [127.0.0.1:8002/docs](http://127.0.0.1:8002/docs)。可用 `--port` 改端口。运行环境为 macOS 或 Linux，依赖清单在 [requirements.txt](requirements.txt)。

## 分析与恢复

1. 输入公开仓库地址、可选分支或 commit，并选择最低运行验证、推理、评测或完整训练。
2. 仓库与设备检测同时开始。若同一目标有多个入口，界面会提示选择其中一个。
3. 工作流把阻塞性未知项保存为待补充状态。可以选用已保存设备、粘贴远程只读探针输出、提交复核清单，或保留未知项并生成报告。
4. 任务历史保存在 SQLite。重启服务后可继续等待中的任务，补充资料会沿用已完成的仓库与阶段分析。

界面展示 LangGraph 分析流程和被分析仓库的复现 DAG。设备评估包含约束、实测值、证据链接及待核实项。需要自动化调用时可使用 `POST /api/tasks`、`GET /api/tasks/{id}`、`POST /api/tasks/{id}/resume` 和 `GET /api/tasks/{id}/report`。恢复请求带上任务当前返回的 `interrupt_id`。

## 本地数据

数据库默认为项目目录下的 `repopilot.sqlite3`，设备快照位于 `environment_profiles`。可用 `REPOPILOT_DB` 和 `REPOPILOT_PROFILES` 指定其他位置。每个数据库同一时间由一个本地服务进程使用。

需要校验已有权重或数据时，把 `REPOPILOT_ARTIFACT_ROOT` 指向已有文件的工作目录，再提交 `ArtifactInventory` 清单。清单把预期 SHA-256、目标阶段、输入路径及兼容性依据绑定到仓库 commit。阶段资源清单使用 `RequirementsManifest`，其中 `coverage_evidence` 记录复核覆盖依据。界面支持粘贴清单 JSON，字段定义也可在 Swagger 中查看。

仓库分析使用 Git 浅快照和静态证据。设备探针为只读操作。报告的 `execution: analysis_only` 表示工作流在输出评估后结束。

## 静态结论与下一步

任务页在设备快照和流程图前按设备展示首要问题、脚本、证据链接和下一步。完整检查仍在设备评估里。没有选定入口时先核对路径。没有设备时先补充快照。每台设备独立排序，先展示硬件阻塞和其他已知阻塞，再展示待核验的输入、依赖或条件覆盖缺口。可选分支的不确定性不单独作为阻塞。

任务详情新增 `report_summary`。原有 `GET /api/tasks/{task_id}/report` 返回完整报告，保存到本机后可以离线生成同一份摘要。从 repopilot-agent 目录运行以下命令，路径替换为已保存的报告。

```bash
python3 -I -S -B repopilot/report_summary.py report.json
```

脚本仅使用 Python 标准库，同时支持标准输入。输入可以是完整的 0.5 静态报告或包含 report 字段的任务详情。输出保留仓库、提交、目标阶段、每台设备的原始结论、保留与跳过的阶段、首要问题及建议。证据不足时 priority 可以为空。摘要不重新判定可行性，不读取目标仓库，不执行安装、下载或验证。原始报告仍是完整证据来源。

### Agent 与宿主工具共用的接口

Python 调用方可以将已解析的报告字典传给 `repopilot.report_summary.summarize_report(report)`。没有项目依赖的宿主也可以调用上述脚本。始终按设备和提交引用证据，保留启动、加载与目标验证状态。未经验证的移植建议不得当作可用替代路线。

使用随附的离线案例检查 CUDA、MPS、未核验权重、训练阶段裁剪和多设备隔离。

```bash
.venv/bin/python -m pytest -q tests/test_report_summary.py
```

## RepoPilot Skill 原型

独立 Agent 和 Skill 共用 `static_outcome.classify` 的判定顺序与 `report_summary.summarize_report` 的报告摘要逻辑。独立 Agent 负责完整仓库扫描、设备探测、工作流和校验。Skill 使用宿主的只读工具查找证据，按设备分别调用标准库脚本。只有宿主提供的证据得到核实，结论才有依据。

从 repopilot-agent 目录把原型构建到新目录。构建会复制指令、界面信息、证据格式和两份共享源码，已有同名目录时停止。修改源码后要重新构建，避免安装包和 Agent 逻辑不一致。

```bash
python3 -I -S -B repopilot/build_skill.py ./dist/skills
```

将生成的 `dist/skills/repopilot` 整个目录放入宿主的技能目录。不要直接使用 `skill_src` 模板目录，它不含共享脚本。Codex 可在新会话中用下面的请求测试。

> 用 $repopilot 静态检查当前固定提交的推理入口。我提供了本机和服务器的设备快照。请分别给出影响启动的证据、待核验输入和下一步，不运行仓库。

已有报告时用 `scripts/report_summary.py` 读取报告或任务详情。只有源码和设备证据时，按[证据输入约定](skill_src/repopilot/references/evidence.md)把单设备、单路径 JSON 通过标准输入交给 `scripts/static_outcome.py`。两者均可通过 `python3 -I -S -B` 运行。只要必要条件覆盖不完整，汇总器会保留待确认或已知阻塞。适配器只验证输入结构，无法独立确认宿主提取的事实。

```bash
.venv/bin/python -m pytest -q tests/test_skill_portable.py tests/test_report_summary.py
```

## 验证

```bash
.venv/bin/python -m pytest -q tests
```

## V0.4 设备快照与 V0.5 静态判断

在可信的 RepoPilot 项目目录使用已有虚拟环境。目标目录仅用于读取磁盘容量。系统信息沿用 macOS/Linux 探针，Python 负责生成 JSON。运行时子进程在 / 下以 -I -S -B 启动，仅补入该解释器的安装目录，不处理用户站点、.pth 或 PYTHONPATH。请使用独立、可信的解释器和 PyTorch 安装。可重复指定 --module 对顶层模块做查找，查找到模块仍需实际启动验证。

```bash
.venv/bin/python -m repopilot.environment_inspector local --workdir . --module numpy --save-dir environment_profiles
.venv/bin/python -m repopilot.environment_inspector import existing.json --device-id lab --save-dir environment_profiles
```

第二条仅适用于已有的远程 JSON 快照，也兼容旧终端输出。不会建立远程连接。pytorch 表示隔离解释器能否导入 torch，cuda 和 mps 来源于 PyTorch 的 is_available()。false 表示当前进程得到否定结果，null 表示缺少测试依据或调用失败。虚拟环境、GPU 可见性及进程权限都可能影响结果。设备快照保存在本机，请勿提交到版本库。

使用新生成的固定 commit 仓库报告 repo.json。先从阶段列表选择目标 ID，使用 V0.3 校验已有的权重和数据，再绑定实际校验文件的设备。下例中的阶段 ID 和路径需与实际报告一致。

```bash
.venv/bin/python -m repopilot.stage_analyzer repo.json
.venv/bin/python -m repopilot.artifact_resolver repo.json --target command:README.md:6 --inventory pins.json --artifact-root ./inputs > resolution.json
.venv/bin/python -m repopilot.feasibility_engine repo.json environment_profiles --artifacts resolution.json --artifact-device local --requirements reviewed.json
```

也可省略清单和产物报告，用 --target 选择阶段。缺少复核范围时保留待确认，已有必要条件不满足时优先报告阻塞。旧仓库报告缺少 startup 证据，需重新分析对应 commit 才能追踪启动导入。报告按设备和阶段列出文件行号、必要性、替代依据、代价与已知问题。static_verdict 只适用于指定目标和路径。为兼容旧调用保留 outcome。startup_validation、target_validation 和 artifact_load_validation 均单独记录为 not_run。

首版静态追踪覆盖常规 Python 入口、直接调用、本地模块、无条件导入、常见设备调用和简单的 --device 或 --config 设备字段。仅对路径实际导入且包名可直接对应的依赖比对明确版本约束。复杂控制流、插件、别名、动态配置和环境标记无法完整解析，需人工复核。未声明的硬件下限不作估算。仓库自带的备选分支仅供复核，未经验证的移植建议不会解除阻塞。

### 单条离线验收命令

```bash
.venv/bin/python -B -m pytest -q -s tests/test_static_path.py
```

[固定样例](../tests/fixtures/static_path/source/README.md) 通过 Git 对象哈希复核 commit，走生产快照扫描、阶段分析、V0.3 本地文件校验和 V0.5 判断。四个主场景使用模拟的设备实测字段与人工复核范围，仅替换设备、权重校验依据或选定入口。样例权重为文本占位文件，不具备真实模型加载能力。全程不运行样例代码、不联网、不安装软件。

[四份静态报告](examples/static-path.json) 可用以下命令重新生成。

```bash
PYTHONPATH=. .venv/bin/python -B tests/test_static_path.py > repopilot/examples/static-path.json
```

### NeuroNet-AD 的 Output 复用

对 Usman548/NeuroNet-AD 的评测入口，在已有 ArtifactInventory 中提供可选的
`neuronet_output` 对象。产物根目录应包含 Output 和命令指定的 checkpoint。清单放在 Output 外部。

- `consumer` 与权重 pin 的评测阶段 ID 相同。仓库 URL 和 commit 沿用外层清单。
- `files` 是相对于 Output 的完整文件路径到 SHA-256 的映射，例如 `Converted/axial/1_1.png`。三个视图都要列出。
- `class_to_idx` 是训练时的类别名到整数标签映射，`mapping_source` 标明训练记录来源。校验器逐项比对目录名排序结果，不能只凭类别数量推断。
- `checkpoint_sha256` 必须与该入口已校验的权重 pin 和本地文件一致。`compatibility_source` 指明所列数据、类别映射与该权重兼容的复核依据。

报告中的 `neuronet_output.missing` 列出按类别和文件名比对后缺失的路径。仅当结构、逐文件摘要、映射和权重兼容依据都通过，才允许裁剪对应预处理依赖。其他仍需要预处理的阶段会继续保留。校验只读取目录和文件字节，不解码图像、不加载模型。来源由清单提供者复核，程序不会验证外部声明的真实性。

## V0.6 实验性本地入口选择

默认关闭。已在本机运行 Ollama 且已有 qwen3:4b 模型时，可在项目根目录启动。

```bash
REPOPILOT_OLLAMA_MODEL=qwen3:4b .venv/bin/python -m repopilot.app
```

命令行分析使用 `--goal inference --ollama-model qwen3:4b`。仅在当前目标没有对应阶段时尝试，支持推理、训练、评测。显式选择阶段时优先尊重用户选择。模型只处理公开快照中的路径、文档命令和源码片段，通过 127.0.0.1:11434 调用本机模型。不会自动拉取模型。每次最多 48 个候选、前 6 个源码预览、3 次决策、2 次按编号查看，受原有文件预算限制。

模型可提议已查看的候选，也可以放弃。程序从 AST 核对主入口或顶层 launch 调用，绑定 commit 和行号，标记 model_candidate。该标记不证明脚本角色正确、启动参数完整或模型可运行。无法确认入口或本机模型调用失败时保留原有分析与警告。设备和产物仍由静态工具核验。

### 单进程入口复核

在网页勾选“仅评估单进程入口”，或在分析请求中设置 `single_process: true`。默认关闭。此选项排除 torchrun、accelerate launch 和 Python 分布式启动器示例。显式目标与约束冲突时返回错误，避免静默切换。CLI 的 repo_analyzer 支持 `--single-process` 配合 `--ollama-model` 生成补充候选，仍保留完整仓库阶段图。

启用本机模型后，如果同类入口都依赖分布式启动器或脚本在当前快照缺失，模型可以复核快照中存在的脚本，包括由分布式命令引用的原脚本。模型候选使用脚本默认路径，不沿用原命令参数。程序核验静态入口锚点，无法保证该脚本内部不会创建更多进程。已有多个有效命令时仍由用户选择。

### 设备选择与实际使用

报告中的 route_mode 区分自动回退（automatic）、显式参数分支（explicit）和参数默认值（default）。selected_backend 表示根据命令与设备快照静态推断的选择。查看 evidence 和 trace 可以核对选择位置及后续使用位置。若前置后端可用性未知，不能直接假设程序会走下一个分支。

当前支持部分 Python 条件表达式和设备选择辅助函数。默认 CUDA 路径阻塞时，帮助文本中的 `--device cpu` 仅作为仓库提供的备选参数。后续回退无法消除之前无条件 CUDA 调用造成的阻塞。启动与目标验证仍需独立记录。

在 repopilot-agent 目录运行 `.venv/bin/python -B -m pytest -q tests/test_device_routes.py` 可离线复测合成样例。

### 设备证据补查

启用本机模型后，若目标阶段的默认入口仍有未解析的 `device=` 参数，程序可在入口选择之外再发起最多 4 次补查决策。每次提供至多 8 条当前快照内的候选语句。模型只能选择编号或停止，程序用 AST 校验参数声明、解析、取值与调用之间的绑定。证据与行号来自原始代码。

当前覆盖同一作用域内的 `parser.parse_args().__dict__`、`args.pop('device')` 与自动回退默认值。带额外命令行参数的入口不使用这项补查。选错语句、模型不可用、证据冲突或预算用尽时，未解析项保留。离线回归可运行 `.venv/bin/python -B -m pytest -q tests/test_evidence_agent.py`。

### 跨文件设备补查

对默认入口中尚未解析的 `model.to(device)` 或 `device=...`，模型可从启动分析已解析的本地 `from … import …` 语句及函数定义中选择候选。每次跨文件消耗两次决策，与同文件补查共享 4 次预算，最多追两层。模型不能提供文件路径或直接指定后端。

当前支持导入别名、无参单一 return 的转发函数、固定 CUDA/MPS 字符串及按可用性回退 CPU 的条件表达式。返回值所在行作为证据，trace 记录导入、返回、赋值和使用位置。遇到装饰器、绑定冲突、复杂分支、循环或预算不足时保留未知。离线测试可运行 `.venv/bin/python -B -m pytest -q tests/test_cross_file_agent.py`。

### 动态选择补查工具

启用本机模型后，默认入口若出现权重来源或动态启动缺口，模型可以结合未解决项和上一步核验结果，选择设备、权重或依赖检查。每次扫描最多增加 4 次规划决策，每轮最多展示 8 项。只有设备缺口时沿用原来的补查流程。停止或响应无效时保留已核验的事实及未解决项。

权重工具检查同一作用域中唯一的字符串赋值与 `torch.load` 的关联，只生成输入路径。依赖工具检查 `importlib.import_module` 的单个字面量模块名，跳过标准库及可能与仓库本地模块同名的情况。模型不能提供新路径或执行指令。当前未实现通用配置追踪。离线测试可运行 `.venv/bin/python -B -m pytest -q tests/test_evidence_planner.py`。

### 默认入口的权重路径

权重补查支持用单个 argparse 字符串默认值拼接 f-string，以及同文件唯一调用方将字符串路径传给加载函数的位置参数或关键字参数。报告保留路径来源和 `torch.load` 使用行。当前只补查无额外参数的入口。参数被改写、多个调用方、复杂表达式或目录越界时保留未知。路径解析成功仅表示存在输入需求，文件、兼容性及加载结果仍需分别核验。

离线回归可运行 `.venv/bin/python -B -m pytest -q tests/test_checkpoint_paths.py tests/test_dynamic_checkpoint_paths.py`。

### 按图片或视频选择推理入口

在页面选择「模型推理」后，可指定图片或视频文件。POST /api/tasks 支持可选字段 `input_kind`，值为 `image` 或 `video`。省略该字段时沿用原流程。该选项只影响推理入口选择，不读取用户的媒体文件，也不修改示例命令。

流程先过滤单进程约束，再检查文档命令中的 `--source`、`--input` 或 `--input-file`。只有文件后缀与请求唯一匹配时才自动选择。同类命令有多条时要求选择，不匹配时保留空目标并说明原因。目录、摄像头、URL 和混合输入不能据此推断类型。匹配示例不代表文件存在或推理成功。

离线测试可运行 `.venv/bin/python -B -m pytest -q tests/test_media_goal.py`。

### 中文目标描述

网页可填写「目标描述」，API 可在 POST /api/tasks 中设置 `goal_text`。例如：

```json
{
  "repository_url": "https://github.com/WongKinYiu/yolov7",
  "ref": "a207844b1ce82d204ab36d87d496728d3d2348e7",
  "goal_text": "我想用自己的图片测试这个模型，只有一台 Mac，不打算训练。"
}
```

本地规则解析一个目标（推理、训练、评测或冒烟测试）及有限的输入、设备和训练偏好。目标文字随任务保存在本机。默认不向模型发送目标文字。未覆盖的措辞可能被忽略或要求改写，请检查报告中的 goal_summary。显式阶段、媒体类型与文本冲突时返回 422。没有描述时沿用原流程。

- 图片和视频仅用于匹配命令示例，不读取私有文件。
- “只有一台 Mac”只使用有 macOS 证据的本机快照。不会开启用户已关闭的本机检测，也不会假设 MPS 可用。缺少快照时需在 Mac 上刷新本机检测并重新提交。
- “不训练”按设备检查剩余阶段。仍依赖训练的路径保留该阶段并说明冲突。只有经原产物规则验证后才能跳过训练。

在 repopilot-agent 目录运行 `.venv/bin/python -B -m pytest -q tests/test_goal_text.py` 复测。

### 本机模型辅助核验目标

配置 `REPOPILOT_OLLAMA_MODEL=qwen3:4b` 后启动应用，在页面勾选目标辅助判断，或在 POST /api/tasks 中设置 `use_intent_model` 为 true。默认关闭。目标文本仅在常规规则无法判断、且存在一个可核对的候选时发给本机 Ollama。请勿填写密钥或私人路径。

支持“把这张街景里的车框出来”“给这段录像中的行人画框”“算一下准确率”“看看能不能启动”等表达。模型只可确认候选或放弃。设备与训练偏好继续由规则检查。原文冲突、模型不可用或放弃时返回 422，可改用明确的阶段与输入类型。工作流持久化已核验的动作，恢复任务时不会重复询问模型。

离线测试可运行 `.venv/bin/python -B -m pytest -q tests/test_semantic_intent.py tests/test_goal_text.py`。

### 分析记录

任务页的「分析记录」分为目标与源码检查、各设备的阶段取舍与设备检查。点击文件和行号可查看固定 commit 的依据。正在等待选择目标的任务可查看已经完成的工具记录。补充材料后会更新当前计划，不会重复追加旧的设备结论。

任务接口中的 `tool_events` 来自入口和证据补查工具。工作流报告中的 `decision_log` 同时包含目标、扫描摘要、选定命令与分设备计划。它概括本次静态分析，不包含模型内部推理或完整提示词。没有调用工具的任务不会生成模拟调用，旧报告缺少记录时仍可正常查看。保留或跳过只指静态计划，不代表任何阶段已实际执行。

离线检查可运行 `.venv/bin/python -B -m pytest -q tests/test_decision_log.py tests/test_goal_text.py`。

### V0.8 有限纠错

入口缺少可验证锚点时，模型会收到失败原因，可在原有三次入口决策内改读其他文件。设备补查时，若选中的变量、参数声明、导入或函数与所追踪的绑定不符，就排除该语句，保留其他候选原编号并允许重新选择。每个设备证据缺口至多改选一次，所有缺口共享原有四次源码检查预算。无效操作、停止、候选耗尽或无法通过完整 AST 校验时保留未知。耗尽预算不会提升文件读取上限。

任务的分析记录保存被排除的行及最终纠错结果，只有通过校验的证据进入设备路径。离线回归可运行 `.venv/bin/python -B -m pytest -q tests/test_replanning.py tests/test_evidence_agent.py tests/test_cross_file_agent.py`。

### V0.8 从源码切换到 JSON 配置

默认入口的源码追踪未能确定权重或设备时，程序检查同一作用域中是否存在唯一、未改写的 JSON 加载关系。只有快照内的固定相对路径才可作为工具候选。模型可选择检查该配置或停止，不能指定其他文件。配置检查与已有规划共用每次扫描 4 次决策预算。关闭模型时不触发这项补查。

支持 `cfg = json.load(open('settings/infer.json'))` 或单独的 `with open(...) as f` 加载块。使用位置限于直接的 `torch.load(cfg['weights'])` 和 `model.to(cfg['device'])` 等顶层字符串键访问，设备只确认固定 CUDA 或 MPS 要求。无法明确追溯的间接引用、动态路径、重复键和配置变更保留未知。仅记录配置键值、读取和使用位置，不核验权重加载。此工具不会把配置文件内容交给模型。

离线回归可运行 `.venv/bin/python -B -m pytest -q tests/test_config_replan.py`。

### V0.8 带参数命令的声明探索

启用本机模型后，对于带显式参数的 Python 入口，模型可以从最多 24 条模块赋值和参数声明中选择待核验的来源。与已有补查流程共享 4 次规划预算。每轮只提供剩余编号和已确认的使用位置数量。模型无法自行提交路径或结论。

当前核验范围为 main 保护块直接调用单参数函数的场景。程序检查模块级设备变量的唯一绑定、可用性回退、参数解析、函数传参以及实际的 torch.load 和 .to 调用。若命令仅覆盖图片参数，可以继续检查权重默认值。遇到权重覆盖、缩写歧义、变量改写或超出核验范围的调用方式时，对应默认值不作为输入证据。权重路径的识别不表示文件可用。

离线回归可运行 `.venv/bin/python -B -m pytest -q tests/test_binding_exploration.py`。
