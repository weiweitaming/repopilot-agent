const labels = {
  queued: "排队中", running: "分析中", waiting_input: "等待补充", completed: "已完成", failed: "失败",
  supported: "可进入验证", software_missing: "当前设备或资源下这条路径阻塞", hardware_insufficient: "当前设备或资源下这条路径阻塞", unknown: "待确认",
  smoke: "最低运行验证", evaluation: "评测", inference: "推理", training: "训练",
  smoke_test: "运行验证", data_acquisition: "获取数据", data_preparation: "准备数据",
  weight_acquisition: "获取权重", precomputation: "预计算",
  master: "初始化", repository: "仓库分析", environment: "设备检测", stages: "阶段分析",
  target: "选择目标", artifacts: "产物解析", feasibility: "可行性评估",
  supplement: "人工补充", decision: "汇总", __start__: "开始", __end__: "结束",
};

const $ = (id) => document.getElementById(id);
let currentTask;
let timer;
let analysisGraph;
let selection = 0;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function button(value, action, className) {
  const node = element("button", value, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function panel(title) {
  const node = element("section", null, "panel");
  if (title) node.append(element("h2", title));
  return node;
}

function badge(value) {
  return element("span", labels[value] || value, "badge " + value);
}

function message(node, text, isError = false) {
  node.textContent = text;
  node.className = "status" + (isError ? " error" : "");
  node.hidden = !text;
}

async function api(path, input) {
  const response = await fetch(path, input === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
  });
  const value = await response.json();
  if (!response.ok) {
    const reason = Array.isArray(value.detail) ? value.detail.map((item) => item.msg).join("；") : value.detail;
    throw new Error(reason || "请求失败（" + response.status + "）");
  }
  return value;
}

function repoName(url) {
  return new URL(url).pathname.slice(1);
}

async function showHistory() {
  const tasks = await api("/api/tasks");
  const history = $("history");
  history.replaceChildren();
  if (!tasks.length) {
    history.append(element("p", "暂无分析任务", "muted"));
    return;
  }
  for (const task of tasks) {
    const item = button(repoName(task.repository_url), () => selectTask(task.id), task.id === currentTask ? "selected" : "");
    item.append(element("small", (labels[task.goal] || task.goal) + " · " + (labels[task.status] || task.status)));
    history.append(item);
  }
}

function graphView(layers, edges, active = []) {
  const scroll = element("div", null, "graph-scroll");
  const layout = element("div", null, "graph");
  const canvas = element("canvas");
  canvas.setAttribute("aria-hidden", "true");
  layout.append(canvas);
  const nodes = new Map();
  for (const layer of layers) {
    const column = element("div", null, "graph-layer");
    for (const node of layer) {
      const item = element("div", node.label, "graph-node" + (active.includes(node.id) ? " active" : ""));
      if (node.description) item.append(element("small", node.description));
      column.append(item);
      nodes.set(node.id, item);
    }
    layout.append(column);
  }
  scroll.append(layout);

  requestAnimationFrame(() => {
    if (!layout.isConnected) return;
    const bounds = layout.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.ceil(bounds.width * ratio);
    canvas.height = Math.ceil(bounds.height * ratio);
    canvas.style.width = bounds.width + "px";
    canvas.style.height = bounds.height + "px";
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(ratio, ratio);
    context.strokeStyle = "#659082";
    context.fillStyle = "#659082";
    context.lineWidth = 1.25;
    for (const edge of edges) {
      const source = nodes.get(edge.source);
      const target = nodes.get(edge.target);
      if (!source || !target) continue;
      const a = source.getBoundingClientRect();
      const b = target.getBoundingClientRect();
      const forward = a.right <= b.left;
      const x1 = (forward ? a.right : a.left) - bounds.left;
      const x2 = (forward ? b.left : b.right) - bounds.left;
      const y1 = a.top + a.height / 2 - bounds.top;
      const y2 = b.top + b.height / 2 - bounds.top;
      context.setLineDash(edge.conditional ? [4, 4] : []);
      context.beginPath();
      context.moveTo(x1, y1);
      if (forward) {
        const middle = (x1 + x2) / 2;
        context.bezierCurveTo(middle, y1, middle, y2, x2, y2);
      } else {
        context.lineTo(x1 - 5, y1);
        context.lineTo(x1 - 5, 8);
        context.lineTo(x2 + 5, 8);
        context.lineTo(x2 + 5, y2);
        context.lineTo(x2, y2);
      }
      context.stroke();
      const tail = forward ? x2 - 5 : x2 + 5;
      context.beginPath();
      context.moveTo(x2, y2);
      context.lineTo(tail, y2 - 3);
      context.lineTo(tail, y2 + 3);
      context.fill();
    }
  });
  return scroll;
}

function analysisDag(nextNodes) {
  const graph = panel("分析流程 DAG");
  if (!analysisGraph) return graph;
  const ordered = [
    ["__start__"], ["master"], ["repository", "environment"], ["stages"], ["target"],
    ["artifacts"], ["feasibility", "supplement"], ["decision"], ["__end__"],
  ];
  const existing = new Set(analysisGraph.nodes.map((node) => node.id));
  const layers = ordered.map((layer) => layer.filter((id) => existing.has(id))
    .map((id) => ({ id, label: labels[id] || id }))).filter((layer) => layer.length);
  graph.append(graphView(layers, analysisGraph.edges, nextNodes));
  return graph;
}

function reproductionDag(dag) {
  const graph = panel("复现阶段 DAG");
  if (!dag || !dag.stages.length) {
    graph.append(element("p", "当前没有已识别的复现阶段。", "muted"));
    return graph;
  }
  const layers = [];
  const assigned = new Set();
  const edges = dag.dependencies.map((edge) => ({ source: edge.producer, target: edge.consumer, artifact: edge.artifact }));
  while (assigned.size < dag.stages.length) {
    const batch = dag.stages.filter((stage) => !assigned.has(stage.stage_id) &&
      edges.every((edge) => edge.target !== stage.stage_id || assigned.has(edge.source)));
    if (!batch.length) break;
    layers.push(batch.map((stage) => ({
      id: stage.stage_id, label: labels[stage.kind] || stage.kind,
      description: stage.entrypoint + (stage.discovery === "console_usage" ? " · 文档用法" : stage.discovery === "model_candidate" ? " · 模型候选" : ""),
    })));
    batch.forEach((stage) => assigned.add(stage.stage_id));
  }
  graph.append(graphView(layers, edges));
  if (edges.length) {
    const details = element("details");
    details.append(element("summary", "阶段依赖"));
    const list = element("ul", null, "checks");
    const names = new Map(dag.stages.map((stage) => [stage.stage_id, stage.entrypoint]));
    for (const edge of edges) list.append(element("li", names.get(edge.source) + " → " + names.get(edge.target) + " · " + edge.artifact));
    details.append(list);
    graph.append(details);
  }
  return graph;
}

function gibibytes(value) {
  if (value == null) return "未知";
  const amount = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 }).format(value / (1024 ** 3));
  return amount + " GiB";
}

function deviceCard(device) {
  const card = element("article", null, "device-card");
  const title = element("div", null, "device-title");
  const local = device.device_type === "local";
  title.append(element("h3", local ? "本机" : device.device_id));
  const captured = Boolean(device.os || device.cpu_model || device.memory_total_bytes || device.gpus?.length);
  title.append(element("span", captured ? "已检测" : "缺少检测数据", "badge" + (captured ? "" : " unknown")));
  card.append(title);
  if (device.observed_at) {
    const observed = new Date(device.observed_at);
    if (!Number.isNaN(observed.getTime())) {
      card.append(element("p", "采集于 " + observed.toLocaleString("zh-CN"), "metadata"));
    }
  }

  const os = device.os === "Darwin" ? "macOS" : device.os;
  const cpu = [
    device.cpu_model,
    device.physical_core_count == null ? null : device.physical_core_count + " 核",
    device.logical_cpu_count == null ? null : device.logical_cpu_count + " 逻辑 CPU",
  ].filter(Boolean).join(" · ");
  const gpus = (device.gpus || []).map((gpu) => {
    const parts = [gpu.name];
    if (gpu.cores != null) parts.push(gpu.cores + " 核");
    if (gpu.memory_type === "unified") parts.push("统一内存");
    else if (gpu.memory_total_bytes != null) parts.push(gibibytes(gpu.memory_total_bytes) + " 显存");
    return parts.join(" · ");
  });
  const availability = value => value == null ? "未知" : value ? "可用" : "不可用";
  const specs = element("dl", null, "device-specs");
  for (const [label, value] of [
    ["系统", [os, device.os_version, device.architecture].filter(Boolean).join(" · ") || "未知"],
    ["CPU", cpu || "未知"],
    ["内存", gibibytes(device.memory_total_bytes)],
    ["GPU", gpus.join("；") || (device.gpu_count === 0 ? "无" : "未知")],
    ["工作目录可用磁盘", gibibytes(device.disk_available_bytes)],
    ["Python", device.software?.python?.version || "未知"],
    ["PyTorch", [device.software?.pytorch?.version, availability(device.pytorch)].filter(Boolean).join(" · ")],
    ["CUDA / MPS", availability(device.cuda) + " / " + availability(device.mps)],
  ]) {
    const item = element("div");
    item.append(element("dt", label), element("dd", value));
    specs.append(item);
  }
  card.append(specs);
  return card;
}

function profileList(devices) {
  const result = element("div", null, "device-list");
  if (!devices.length) result.append(element("p", "暂无设备清单", "muted"));
  for (const device of devices) result.append(deviceCard(device));
  return result;
}

function evidenceLink(evidence) {
  if (!evidence?.url) return null;
  const url = new URL(evidence.url, location.origin);
  if (url.origin !== "https://github.com") return null;
  const anchor = element("a", evidence.path + ":" + evidence.line_start);
  anchor.href = url.href;
  anchor.target = "_blank";
  anchor.rel = "noopener";
  return anchor;
}

function checksList(checks) {
  const list = element("ul", null, "checks");
  for (const check of checks) {
    const observation = check.observed == null ? "" : " · 实测 " + check.observed;
    const state = { met: "满足", unmet: "未满足", unknown: "待确认" }[check.status] || check.status;
    const line = element("li", state + " · " + check.field + observation + " · " + check.detail);
    const evidence = check.evidence || check.requirements?.[0]?.evidence;
    const link = evidenceLink(evidence);
    if (link) line.append(" · ", link);
    if (check.route_mode || check.trace?.length) {
      for (const source of check.trace || []) {
        const anchor = evidenceLink(source);
        if (anchor) line.append(" · ", anchor);
      }
      if (check.known_issue && check.known_issue !== check.detail) line.append(" · ", check.known_issue);
    }
    if (check.porting_suggestion) line.append(" · ", check.porting_suggestion, " · ", check.cost);
    if (check.bypass === "verified_input") line.append(" · ", check.cost);
    list.append(line);
  }
  return list;
}

function renderReport(task) {
  const report = panel("设备评估");
  const data = task.report;
  report.append(element("p", "仅评估所选路径。尚未验证启动、权重加载或目标结果。", "metadata"));
  if (!data.remaining_dag.stages.length) {
    report.append(element("p", "当前目标没有可评估的复现阶段。下方仅列出已核对的仓库声明。", "metadata"));
  } else if (!data.devices.length) {
    report.append(element("p", "当前没有可评估的设备。", "muted"));
  }
  const stages = new Map((task.reproduction_dag || data.remaining_dag).stages.map((stage) => [stage.stage_id, stage]));
  for (const device of data.devices) {
    const section = element("details", null, "report-device");
    section.open = true;
    const header = element("summary", device.device_id + " · ");
    if (device.stages.length) header.append(badge(device.outcome));
    else header.append("无阶段评估");
    section.append(header);
    if (device.retained_stages && device.skipped_stages) {
      const describe = ids => ids.map(id => {
        const stage = stages.get(id);
        return stage ? (labels[stage.kind] || stage.kind) + " (" + stage.entrypoint + ")" : id;
      }).join("、") || "无";
      section.append(element("p", "保留阶段 · " + describe(device.retained_stages), "metadata"),
                     element("p", "跳过阶段 · " + describe(device.skipped_stages), "metadata"));
    }
    for (const stage of device.stages) {
      const stageData = stages.get(stage.stage_id);
      const heading = stageData ? (labels[stageData.kind] || stageData.kind) + " · " + stageData.entrypoint : stage.stage_id;
      section.append(element("h3", heading), checksList(stage.checks));
    }
    if (!device.stages.length && device.repository_checks.length) {
      section.append(element("h3", "仓库声明"), checksList(device.repository_checks));
    }
    report.append(section);
  }
  const json = element("a", "查看 JSON 报告");
  json.href = "/api/tasks/" + task.id + "/report";
  json.target = "_blank";
  json.rel = "noopener";
  report.append(json);
  return report;
}

function labelInput(caption, input, name) {
  const label = element("label", caption);
  input.name = name;
  label.append(input);
  return label;
}

function renderEntryOptions(form, prompt) {
  const select = element("select");
  const hints = element("ul", null, "checks entry-hints");
  const summary = element("p", "", "metadata");
  summary.setAttribute("aria-live", "polite");
  const search = element("input");
  search.type = "search";
  const all = prompt.options;
  const ids = new Set(prompt.shortlist || []);
  const subset = all.filter(o => ids.has(o.stage_id));
  let focused = subset.length > 0 && subset.length < all.length;
  const searchable = focused || all.length >= 5 || all.some(o => o.hint);
  const toggle = button("", () => {
    focused = !focused;
    search.value = "";
    render();
  });
  if (focused) form.append(toggle);
  if (searchable) {
    form.append(labelInput("筛选入口（脚本、标题或参数）", search, "entry_filter"), summary);
    search.addEventListener("input", render);
    search.addEventListener("keydown", event => {
      if (event.key === "Enter") event.preventDefault();
    });
  }
  form.append(hints, labelInput("复现入口", select, "stage_id"));
  select.required = true;

  function render() {
    const pool = focused ? subset : all;
    const query = search.value.trim().toLowerCase();
    const visible = pool.filter(o => [o.entrypoint, o.command, o.hint].join(" ").toLowerCase().includes(query));
    toggle.textContent = focused ? "查看全部 " + all.length + " 个候选" : "只看建议入口";
    const reason = prompt.match === "path" ? "名称匹配" : "本机模型建议，待确认";
    summary.textContent = (focused ? reason + " · " : "") +
      (visible.length ? "显示 " + visible.length + " / " + all.length + " 个候选" : "没有匹配的入口，请调整筛选条件。");
    hints.replaceChildren();
    const placeholder = element("option", "请选择入口");
    placeholder.value = "";
    placeholder.disabled = placeholder.selected = true;
    select.replaceChildren(placeholder);
    for (const option of visible) {
      if (option.hint) {
        const note = option.suggested ? "本机模型建议，待确认 · " : "";
        hints.append(element("li", note + option.entrypoint + " · " + option.hint));
      }
      const kind = { image: "图片 · ", video: "视频 · " }[option.input_kind] || "";
      const line = option.hint && option.evidence ? "L" + option.evidence.line_start + " · " : "";
      const node = element("option", line + kind + (option.command || option.entrypoint));
      node.value = option.stage_id;
      select.append(node);
    }
    hints.hidden = !hints.childElementCount;
  }
  render();
}

function renderPrompt(task, prompt) {
  const panelNode = panel("等待补充");
  panelNode.append(element("p", prompt.question, "metadata"));
  const status = element("p");
  status.setAttribute("role", "status");
  status.hidden = true;
  const form = element("form");
  const primary = element("button", prompt.kind === "target_stage" ? "确认目标" : "继续评估", "primary");
  primary.type = "submit";

  async function resume(payload) {
    primary.disabled = true;
    skip.disabled = true;
    message(status, "正在提交…");
    try {
      await api("/api/tasks/" + task.id + "/resume", { interrupt_id: prompt.id, ...payload });
      selectTask(task.id);
    } catch (error) {
      message(status, error.message, true);
      primary.disabled = false;
      skip.disabled = false;
    }
  }

  function payload(data) {
    if (prompt.kind === "target_stage") return { action: "select_stage", stage_id: data.get("stage_id") };
    const output = data.get("output");
    const fields = { action: "supplement" };
    if (output?.trim()) {
      if (!data.get("device_id")?.trim()) throw new Error("请填写设备 ID。");
      fields.probes = [{ device_id: data.get("device_id"), device_type: data.get("device_type"), output }];
    }
    const saved = data.getAll("saved_devices");
    if (saved.length) fields.device_ids = saved;
    for (const key of ["artifact_inventory", "requirements"]) {
      if (data.get(key)?.trim()) fields[key] = JSON.parse(data.get(key));
    }
    return fields;
  }

  if (prompt.kind === "target_stage") {
    renderEntryOptions(form, prompt);
  } else {
    const requests = element("ul", null, "checks");
    for (const item of prompt.items) requests.append(element("li", [item.device_id, item.field, item.detail].filter(Boolean).join(" · ")));
    form.append(requests);
    if (!prompt.local_only) {
      const deviceSelect = element("select");
      deviceSelect.multiple = true;
      api("/api/devices").then((devices) => {
        for (const device of devices) {
          const option = element("option", device.device_id);
          option.value = device.device_id;
          deviceSelect.append(option);
        }
      }).catch((error) => message(status, error.message, true));
      form.append(labelInput("选用已保存的设备", deviceSelect, "saved_devices"));
    }
    if (prompt.probe_command) {
      const probe = element("details");
      probe.append(element("summary", "Linux 只读探针"), element("pre", prompt.probe_command));
      form.append(probe);
      const row = element("div", null, "form-row");
      const types = element("select");
      for (const [id, name] of [["ssh", "SSH"], ["web_terminal", "网页终端"], ["remote", "远程"]]) {
        const option = element("option", name);
        option.value = id;
        types.append(option);
      }
      row.append(labelInput("新设备 ID", element("input"), "device_id"), labelInput("设备类型", types, "device_type"));
      form.append(row, labelInput("粘贴设备 JSON 或探针输出", element("textarea"), "output"));
    }
    const advanced = element("details");
    advanced.append(element("summary", "提供复核清单"));
    if (prompt.accepts_artifact_pins) advanced.append(labelInput("本机产物清单 JSON", element("textarea"), "artifact_inventory"));
    advanced.append(labelInput("阶段资源清单 JSON", element("textarea"), "requirements"));
    form.append(advanced);
  }
  const skip = button("保留未知项并生成报告", () => resume({ action: "finish" }));
  const actions = element("div", null, "actions");
  actions.append(primary, skip);
  form.append(actions, status);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    try {
      resume(payload(new FormData(form)));
    } catch (error) {
      message(status, error.message, true);
    }
  });
  panelNode.append(form);
  return panelNode;
}

function decisionPanel(task) {
  const log = task.report?.decision_log ?? task.tool_events ?? [];
  if (!log.length) return null;
  const view = panel("分析记录");
  const stages = new Map((task.reproduction_dag?.stages || []).map(s => [s.stage_id, s]));
  const groups = new Map();
  for (const event of log) {
    const key = event.device_id;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(event);
  }
  const states = { unknown: "待确认", retained: "保留", skipped: "跳过", blocked: "未满足" };
  for (const [device, events] of groups) {
    const group = element("details", null, "decision-group");
    group.open = true;
    const title = device ? (device === "local" ? "本机" : device) + " · 阶段取舍与设备检查" : "目标与源码检查";
    const summary = element("summary", title);
    summary.append(element("span", events.length + " 条", "log-count"));
    const list = element("ol", null, "decision-list");
    for (const event of events) {
      const row = element("li", null, "log-" + event.status);
      const head = element("div", null, "log-head");
      const stage = stages.get(event.stage_id);
      if (states[event.status]) head.append(element("span", states[event.status], "log-state"));
      const name = stage && ["retained", "skipped"].includes(event.status)
        ? (labels[stage.kind] || stage.kind) + " · " + event.action : event.action;
      head.append(element("strong", name));
      row.append(head, element("p", event.detail));
      if (event.sources.length) {
        const links = element("div", null, "log-links");
        for (const source of event.sources) {
          const link = evidenceLink(source);
          if (link) links.append(link);
        }
        row.append(links);
      }
      list.append(row);
    }
    group.append(summary, list);
    view.append(group);
  }
  view.append(element("p", "仅记录静态分析。未启动目标代码或加载权重。", "metadata"));
  return view;
}

function summaryPanel(data) {
  const view = panel("静态结论与下一步");
  const scope = data.target_stages.length ? "仅限所选路径" : "尚未选定入口";
  view.append(element("p", scope + " · 启动、产物加载和目标结果均未验证", "metadata"));
  if (!data.devices.length) {
    view.append(element("p", "请先选择本机或导入已有设备快照，再评估这条路径。"));
  }
  for (const device of data.devices) {
    const card = element("article", null, "priority-card");
    const title = element("div", null, "task-header");
    title.append(element("h3", device.device_id));
    if (device.retained_stages.length && data.target_stages.length) title.append(badge(device.outcome));
    card.append(title);
    const issue = device.priority;
    if (issue) {
      const status = issue.status === "unmet" ? "未满足" : "待核实";
      const line = element("p", status + " · " + issue.field + " · " + issue.detail);
      const where = element("p", issue.entrypoint, "metadata");
      const link = evidenceLink(issue.evidence);
      if (link) where.append(" · ", link);
      else if (issue.evidence) where.append(" · ", issue.evidence.path + ":" + issue.evidence.line_start);
      if (issue.observed != null) where.append(" · 实测 " + issue.observed);
      card.append(line, where);
    }
    const next = element("p", null, "next-step");
    next.append(element("strong", "下一步"), "　", device.next_step);
    card.append(next);
    view.append(card);
  }
  return view;
}

function renderTask(task) {
  const content = $("task");
  content.replaceChildren();
  const overview = panel();
  const heading = element("div", null, "task-header");
  heading.append(element("h2", repoName(task.repository_url)), badge(task.status));
  overview.append(heading, element("p", (labels[task.goal] || task.goal) + (task.commit ? " · " + task.commit : ""), "metadata"));
  if (!task.report_summary && task.decision && task.report?.remaining_dag.stages.length) overview.append(badge(task.decision.outcome));
  if (task.error) overview.append(element("p", task.error, "error"));
  for (const note of task.notes) {
    const description = note === "No documented stage matches the requested goal"
      ? "未找到与本次目标匹配的复现阶段。"
      : note;
    overview.append(element("p", description, "metadata"));
  }
  content.append(overview);
  if (task.report_summary) content.append(summaryPanel(task.report_summary));
  if (task.environments.length) {
    const snapshots = panel("本次分析使用的设备快照");
    snapshots.append(profileList(task.environments));
    content.append(snapshots);
  }
  for (const prompt of task.interrupts) content.append(renderPrompt(task, prompt));
  const decisions = decisionPanel(task);
  if (decisions) content.append(decisions);
  content.append(analysisDag(task.next_nodes), reproductionDag(task.report?.remaining_dag || task.artifact_resolution?.remaining_dag || task.reproduction_dag));
  if (task.report) content.append(renderReport(task));
}

async function selectTask(id) {
  window.clearTimeout(timer);
  currentTask = id;
  history.replaceState(null, "", "#" + id);
  const selected = ++selection;
  try {
    const task = await api("/api/tasks/" + id);
    if (selected !== selection) return;
    renderTask(task);
    await showHistory();
    if (selected === selection && ["queued", "running"].includes(task.status)) {
      timer = window.setTimeout(() => selectTask(id), 950);
    }
  } catch (error) {
    if (selected === selection) message($("form-status"), error.message, true);
  }
}

function updateMediaGoal() {
  const fields = $("analysis-form").elements;
  const visible = !fields.goal.value || fields.goal.value === "inference";
  $("media-goal").hidden = !visible;
  fields.input_kind.disabled = !visible;
}
$("analysis-form").elements.goal.addEventListener("change", updateMediaGoal);
updateMediaGoal();

$("analysis-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const submit = form.querySelector("button[type=submit]");
  const data = new FormData(form);
  submit.disabled = true;
  message($("form-status"), "正在创建任务…");
  try {
    const payload = {
      repository_url: data.get("repository_url").trim(), ref: data.get("ref").trim() || null,
      single_process: data.has("single_process"), inspect_local: data.has("inspect_local"),
    };
    if (data.has("use_intent_model")) payload.use_intent_model = true;
    if (data.get("goal")) payload.goal = data.get("goal");
    if (data.get("goal_text")?.trim()) payload.goal_text = data.get("goal_text").trim();
    if (data.get("input_kind")) payload.input_kind = data.get("input_kind");
    for (const key of ["requirements", "artifact_inventory"]) {
      if (data.get(key)?.trim()) payload[key] = JSON.parse(data.get(key));
    }
    const task = await api("/api/tasks", payload);
    message($("form-status"), "");
    selectTask(task.id);
  } catch (error) {
    message($("form-status"), error.message, true);
  } finally {
    submit.disabled = false;
  }
});

async function refreshDeviceList() {
  const devices = await api("/api/devices");
  $("saved-devices").replaceChildren(profileList(devices));
  const local = devices.find((device) => device.device_type === "local" && device.device_id === "local");
  if (local) $("home-local").replaceChildren(deviceCard(local));
  return local;
}

async function showLocalDevice(refresh = false) {
  const control = $("refresh-home-local");
  const status = $("home-device-status");
  control.disabled = true;
  message(status, "");
  try {
    if (!refresh && await refreshDeviceList()) return;
    message(status, "正在检测本机…");
    const local = await api("/api/devices/local", {});
    $("home-local").replaceChildren(deviceCard(local));
    message(status, "");
    return local;
  } catch (error) {
    if (!$("home-local").querySelector(".device-card")) {
      $("home-local").replaceChildren(element("p", "没有可用的本机设备清单。", "muted"));
    }
    message(status, error.message, true);
  } finally {
    control.disabled = false;
  }
}

$("refresh-home-local").addEventListener("click", () => showLocalDevice(true));

$("devices-button").addEventListener("click", async () => {
  $("device-dialog").showModal();
  try { await refreshDeviceList(); } catch (error) { message($("device-status"), error.message, true); }
});

$("refresh-local").addEventListener("click", async (event) => {
  const control = event.currentTarget;
  control.disabled = true;
  try {
    await api("/api/devices/local", {});
    await refreshDeviceList();
    message($("device-status"), "本机清单已更新。");
  } catch (error) {
    message($("device-status"), error.message, true);
  } finally {
    control.disabled = false;
  }
});

$("device-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  try {
    await api("/api/devices/import", Object.fromEntries(new FormData(form)));
    await refreshDeviceList();
    form.reset();
    message($("device-status"), "设备已保存。");
  } catch (error) {
    message($("device-status"), error.message, true);
  }
});

Promise.all([api("/api/analysis-dag"), showHistory()]).then(([graph]) => {
  analysisGraph = graph;
  const id = location.hash.slice(1);
  if (/^[0-9a-f-]{36}$/.test(id)) selectTask(id);
}).catch((error) => message($("form-status"), error.message, true));

showLocalDevice();
