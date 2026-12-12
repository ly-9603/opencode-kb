# opencode-kb (v2.2.0)

面向 **Windows 与 Linux 独立内网个人使用** 的零权重、纯 PyPI、开源（MIT）AI 知识库、**10 工具 MCP Server（含 `kb://` 资源与 Prompts）** 与 **零 CDN 本地 Web 工作台**，专为 **`opencode` + `DeepSeek-V4.1-Flash-1017`** 协同设计。

> **版本说明**：`v2.2.0` 在 Schema 200 架构上全面升级为日常高效率整理与检索工作台——新增 `kb_read_asset` 多模态看图与 `kb_update_doc` 分类标签修订工具、`kb://` 资源与工作流 Prompt、`update-doc`/`enrich`/`lint`/`init-opencode`/`watch` CLI 命令、纯标准库 HTML/CSV/TSV/XML/LOG 解析、两阶段向量检索与 SQLite 性能加固，以及本地 Web 安全防护（`Host`/`Origin` CSRF 防护 + `allowed_ingest_roots` 边界限制）和工作台 UI（元数据弹窗、看图灯箱、代码块一键复制、表格滚动与 `<mark>` 命中高亮）。`v2.0.0`/`v2.1.0` 工作区可直接平滑升级；更早 `v1.x` 工作区运行一次 `opencode-kb rebuild` 即可无损重建索引。

---

## 核心特性

1. **100% 纯 PyPI 开源依赖（MIT / Apache 2.0）**：仅依赖 PyPI 标准包与预编译 wheel（`mcp`、`openai`、`httpx`、`starlette`、`uvicorn`、`pdfplumber`、`pypdfium2`、`python-docx`、`python-pptx`、`openpyxl`、`pydantic`、`pyyaml`、`Pillow`，可选 `jieba`），Windows 与 Linux 原生各自一条命令即装即用，**无需 Docker、无需 GPU、无需拷贝任何外部模型权重**。
2. **4 路加权中文混合检索 + 零/弱命中自愈**：
   - **写入期长文目录感知语义物化 + 零成本分块上下文**：超长文档自动提取全局 Markdown 目录（TOC）+ 首尾摘要送 `DeepSeek-V4.1-Flash-1017` 生成摘要、中英文同义词及反向问题；分块索引自动附带 `[title > section]` 上下文且不污染原文展示。
   - **4 路 RRF 融合**：文档级 `docs_fts` + 纯分块 `chunks_fts`（`jieba` / 纯 Python 二元组 + 停用词过滤，强化 `C++`/`C#`/`.NET` 技术词保留）+ `AND` 核心词精准提权 + 中英边界分离 `trigram` 子串检索；支持 `topic`、`tag` 与 `only_notes` 过滤。
   - **零/弱命中自扩展与 Listwise 精排**：零命中或极弱命中时自动向 DeepSeek 请求同义词扩检；命中后先过滤低分噪声候选再送 DeepSeek 做 Listwise 精排，带指数退避重试与离线降级。
   - **可选内部 Embedding Hook**：配置 `EMBEDDING_API_URL` + `EMBEDDING_MODEL` 即可启用两阶段余弦向量检索（纯 Python `array('f')` 存储于 `chunk_vectors`，零 numpy 依赖）。
3. **零 CDN 本地 Web 工作台与安全边界（`opencode-kb ui`）**：
   - 严格绑定本地环回，内置 `Host` 白名单校验、写操作 `Origin`/`Sec-Fetch-Site: cross-site` CSRF 拦截、CSP 安全响应头，以及 `POST /api/ingest` 仅允许 `kb_root` 与 `web.allowed_ingest_roots` 白名单目录路径的安全防护；
   - 支持 **检索与精读**（中文人话命中通道徽标、`search` 结果 `<mark>` 高亮、URL Hash 状态同步、代码块一键复制工具栏、宽表格横向滚动容器、提取附图灯箱放大预览、`编辑分类/标签` 原地修改弹窗、章节目录跳转与“追加到此笔记”）、**Wiki 地图**（`INDEX`/`TAGS`/主题页与文档链接无刷新 SPA 跳转）、**沉淀笔记**（覆盖/追加双模式 + 已有标题自动回填原主题与标签）、**入库与维护**（流式大小防护的拖拽上传、扫描、清理、弹窗确认全量重建、结构化可读 Doctor / Lint / Enrich 汇总卡片与折叠原始 JSON、自定义词典热添加与浅色/深色/跟随系统主题切换）。
4. **智能 PDF 视觉路由、中文编码与多格式解析**：内置纯标准库 `.html`/`.htm`（自动剥离脚本与样式）、`.csv`/`.tsv`、`.xml` 与 `.log` 解析器；自动识别 UTF-8 BOM 与 Windows 内网常见 `GB18030`/`GBK` 文本编码，支持中文版 Word（`标题`/`标题 1~4`）样式、XLSX 前导空行跳过与 PPTX 组合图形/图片占位符提取；PDF 视觉转录自动降级顶层标题保护章节切片，并发多模态转录 Markdown 表格与 Mermaid 架构图。
5. **结构安全与原子落盘**：分块器精确匹配与自动闭合/重开变长代码围栏，超长 Markdown 表格切分时自动在续块顶部重复表头；UTF-8 字节安全文件 slug 与 Windows 保留名防护；配置、Markdown 与 Wiki 全部采用临时文件 + `os.replace` 原子写入。

---

## 目录结构

```text
my-kb/
├── raw/                     # 原始 PDF / Word / PPT / Excel / Markdown / 代码
├── docs/                    # 解析后的规范 Markdown（含 YAML Frontmatter）
│   └── assets/<doc_id>/     # 提取的扫描页/架构图 PNG
├── notes/                   # 通过 kb_save_note 或 Web 控制台沉淀/追加的笔记
├── wiki/
│   ├── INDEX.md             # 全局知识地图
│   ├── TAGS.md              # 全局标签索引
│   └── <topic>.md           # 主题摘要导航页
├── .kb/
│   ├── kb_index.sqlite      # 单文件索引（Schema 200，可随时 rebuild 重建）
│   └── custom_dict.txt      # 内网专有名词/缩写词典（修改后热重载）
└── kb_config.yaml           # 配置文件
```

---

## 快速安装（Windows & Linux 通用）

```bash
git clone https://github.com/ly-9603/opencode-kb.git
cd opencode-kb

pip install -e .
pip install jieba   # 可选推荐，若内网 PyPI 有提供
```

---

## 初始化、配置与启动方式

### 1. 初始化与配置

```bash
opencode-kb init --kb-root D:/my-kb        # Linux 替换为 ~/my-kb
```

通过环境变量（推荐，优先级高于 YAML）或 `kb_config.yaml`（参考 [kb_config.example.yaml](kb_config.example.yaml)）配置内网模型：
- `KB_ROOT`：知识库目录
- `LLM_BASE_URL`：内网 OpenAI 兼容接口地址
- `DEEPSEEK_API_KEY`（或 `LLM_API_KEY`）：接口密钥
- `LLM_MODEL`：默认 `DeepSeek-V4.1-Flash-1017`
- 可选向量检索：`EMBEDDING_API_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`
- 本地 Web `POST /api/ingest` 白名单：在 `kb_config.yaml` 的 `web.allowed_ingest_roots` 中配置允许从网页端直接触发本地路径入库的额外目录（默认仅允许 `kb_root` 内路径）

### 2. 启动本地 Web 控制台（推荐日常整理与可视化精读）

```bash
opencode-kb ui --kb-root D:/my-kb --open
# 默认监听 http://127.0.0.1:8182/
```

### 3. 接入 `opencode`

将 [opencode.json.example](opencode.json.example) 与 [AGENTS.md.example](AGENTS.md.example) 合并至 `~/.config/opencode/` 即可通过 `stdio` 调用知识库。

若在 Linux 或本地后台以常驻 HTTP 模式运行 MCP Server：

```bash
opencode-kb serve --transport streamable-http --host 127.0.0.1 --port 8181 --kb-root ~/my-kb
```

可在 `opencode.json` 的 `mcp` 节点中改用 `remote` 配置接入：

```json
{
  "mcp": {
    "personal-kb": {
      "type": "remote",
      "url": "http://127.0.0.1:8181/mcp",
      "enabled": true
    }
  }
}
```

---

## 常用 CLI 命令

```bash
# 查看已安装版本
opencode-kb --version

# 增量入库 raw/ 或指定目录（SHA-256 跳过未变更文件）
opencode-kb ingest --kb-root D:/my-kb

# 添加内网专有名词到分词词典（热生效）
opencode-kb add-term "微通道热解耦" "DeepSeekV4" --kb-root D:/my-kb

# 检索（支持主题、标签、仅搜笔记与额外同义词）
opencode-kb search "内存溢出" --tag oom --notes-only --extra OOM --kb-root D:/my-kb

# 新增或追加一条个人经验笔记
opencode-kb save-note --kb-root D:/my-kb --title "K8s OOM排查" --topic "运维" --tags "k8s,oom" --content "..."
opencode-kb save-note --kb-root D:/my-kb --title "K8s OOM排查" --topic "运维" --append --content "补充 cgroup v2 核对步骤"

# 一键为当前项目生成 opencode.json 与 AGENTS.md 配置片段
opencode-kb init-opencode --kb-root D:/my-kb --project-dir .

# 浏览条目、标签、Wiki 与健康诊断
opencode-kb list --topic "运维" --kb-root D:/my-kb
opencode-kb tags --kb-root D:/my-kb
opencode-kb wiki TAGS --kb-root D:/my-kb
opencode-kb doctor --check-llm --kb-root D:/my-kb

# 修订分类/标签、体检 Lint、离线条目语义补全与自动监听入库
opencode-kb update-doc <doc_id> --topic "网络架构" --tags "gateway,timeout" --kb-root D:/my-kb
opencode-kb lint --kb-root D:/my-kb
opencode-kb enrich --limit 20 --kb-root D:/my-kb
opencode-kb watch --interval 3.0 --kb-root D:/my-kb

# 删除条目 / 清理失效记录 / 清空失败日志 / 重建索引
opencode-kb delete <doc_id> --delete-files --kb-root D:/my-kb
opencode-kb prune --kb-root D:/my-kb
opencode-kb clear-failures --kb-root D:/my-kb
opencode-kb rebuild --kb-root D:/my-kb
```

---

## 暴露给 `opencode` 的 MCP 工具、资源与 Prompt

### 10 个 MCP Tools
全部工具均已配置可读 `title` 与 MCP `ToolAnnotations`（精确声明 `readOnlyHint`、`destructiveHint`、`idempotentHint`、`openWorldHint`，便于 `opencode` 自动区分只读检索与破坏性删除操作）：

- `kb_browse_wiki(topic?, max_chars=25000)`：浏览 `INDEX.md`、`TAGS.md`（传 `'TAGS'`）或指定主题页（只读幂等）
- `kb_search(query, extra_terms?, topic?, tag?, only_notes=False, top_k=8, rerank=True)`：4 路加权混合检索 + 零/弱命中自扩展 + Listwise 精排，`top_k` 自动夹紧至 `[1, 50]`（只读幂等）
- `kb_read_doc(doc_id, section?, max_chars=30000)`：读取整篇或按章节切片原文及关联图片路径；章节未命中或内容截断时返回 `available_sections` 引导切片精读（只读幂等）
- `kb_read_asset(asset_path)`：按 `kb_read_doc` 返回的 `assets` 相对路径读取架构图或扫描页原图并返回 MCP `Image`（只读幂等）
- `kb_save_note(title, content, topic?, tags?, mode="overwrite")`：保存或追加（`mode="append"`）经验笔记；追加模式省略 `topic` 时自动保留原笔记主题
- `kb_update_doc(doc_id, topic?, tags?, summary?)`：修订已有文档或笔记的主题分类、标签列表或摘要并同步更新索引与 Wiki（不改正文）
- `kb_ingest(path?, force=False, use_llm=True)`：增量解析并入库文件/目录，支持 `use_llm=False` 离线快入与结构化错误返回
- `kb_list_docs(topic?, tag?, only_notes=False, limit=50)`：按条件列出文档/笔记元数据（只读幂等）
- `kb_delete(doc_id, delete_files=False)`：按精确 `doc_id`/路径/标题删除指定文档或笔记记录，杜绝模糊误删（`destructiveHint=True`）
- `kb_status()`：查看知识库统计、向量/分词状态与失败记录（只读幂等）

### Read-Only MCP Resources & Prompts
- **Resources**：`kb://wiki/index`（全局目录）、`kb://wiki/tags`（全局标签索引）、`kb://doc/{doc_id}`（按 `doc_id` 读取 Markdown 原文）
- **Prompts**：`kb_research_topic(question)`（先 Wiki 再检索与精读/看图的标准调研流程）、`kb_capture_troubleshooting_note(issue, resolution)`（结构化故障沉淀引导）
