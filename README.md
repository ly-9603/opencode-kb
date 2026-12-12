# opencode-kb (v0.2.0)

面向 **Windows 与 Linux 独立内网个人使用** 的零权重、纯 PyPI、开源（MIT）AI 知识库与 MCP Server，专为 **`opencode` + `DeepSeek-V4.1-Flash-1017`** 协同设计。

## 核心架构特性

在**不能放外部本地模型权重、不能拉 GitHub Release 二进制、无 Docker、无 GPU、但可通内网 PyPI 且已有 `DeepSeek-V4.1-Flash-1017` 对话/多模态 API** 的内网环境中，`opencode-kb` 采用 **“零本地权重 + 4 路加权单文件 SQLite 检索 + DeepSeek 写入期物化/并发视觉解析/精排 + LLM-Wiki”** 架构：

1. **100% 纯 PyPI 开源依赖（MIT / Apache 2.0）**：仅依赖 PyPI 标准包与预编译 wheel（`mcp`、`openai`、`httpx`、`pdfplumber`、`pypdfium2`、`python-docx`、`python-pptx`、`openpyxl`、`pydantic`、`pyyaml`、`Pillow`，可选 `jieba`），Windows 与 Linux 原生各自一条命令即装即用。
2. **4 路加权中文混合检索 + 零命中自愈**：
   - **写入期长文目录感知语义物化**：超长文档自动提取全局 Markdown 目录（TOC）+ 首尾摘要送 `DeepSeek-V4.1-Flash-1017` 生成摘要、中英文同义词及反向问题。
   - **4 路 RRF 融合**：文档级 `docs_fts`（防长文多块权重膨胀） + 分块 `chunks_fts`（`jieba` / 纯 Python 二元组 + 停用词过滤） + `AND` 核心词精准提权 + 中英边界分离的 `trigram` 子串检索；支持 `topic`、`tag` 与 `only_notes` 过滤。
   - **零命中自扩展与 Listwise 精排**：零命中时自动向 DeepSeek 请求同义词扩检；命中后送 DeepSeek 做 Listwise 精排，带指数退避重试与无感离线降级。
   - **未来内部 Embedding Hook**：配置 `EMBEDDING_API_URL` + `EMBEDDING_MODEL` 即可无痛启用第 5 路余弦向量检索（纯 Python `array('f')` 存储于 `chunk_vectors`，零 numpy 依赖）。
3. **智能 PDF 视觉路由与并发解析**：
   - 自动过滤页眉/页脚小 Logo，仅对扫描页、显著大图或稀疏文本矢量框图页触发 `pypdfium2` 渲染；
   - 多页及 DOCX/PPTX 配图采用 `SHA-256` 去重后并发调用多模态接口转录 Markdown 表格与 Mermaid 架构图。
4. **结构安全与原子落盘**：
   - 分块器精确匹配变长代码围栏（` ``` ` / ` ```` `），超长 Markdown 表格切分时自动在每块顶部重复表头；
   - 所有配置文件、Markdown、Wiki 页面均采用临时文件 + `os.replace` 原子写入，`init` 绝不把环境变量密钥写入 `kb_config.yaml`。
5. **LLM-Wiki 与完整生命周期管理**：
   - 自动维护 `wiki/INDEX.md`、`wiki/TAGS.md` 与主题页（>15 条时自动生成快速索引表）；
   - `save_note` 支持 `overwrite` / `append` 追加模式，并支持 `list`、`delete`、`prune`、`add-term`、`doctor` 与 `rebuild`。

---

## 目录结构

```text
my-kb/
├── raw/                     # 原始 PDF / Word / PPT / Excel / Markdown / 代码
├── docs/                    # 解析后的规范 Markdown（含 YAML Frontmatter）
│   └── assets/<doc_id>/     # 提取的扫描页/架构图 PNG
├── notes/                   # opencode 通过 kb_save_note 沉淀或追加的笔记
├── wiki/
│   ├── INDEX.md             # 全局知识地图
│   ├── TAGS.md              # 全局标签索引
│   └── <topic>.md           # 主题摘要导航页
├── .kb/
│   ├── kb_index.sqlite      # 单文件索引（Schema v2，含自动迁移，可随时重建）
│   └── custom_dict.txt      # 内网专有名词/缩写词典（修改后热重载）
└── kb_config.yaml           # 配置文件
```

---

## 快速安装（Windows & Linux 通用）

```bash
git clone <你的源码地址>/opencode-kb.git
cd opencode-kb

pip install -e .
pip install jieba   # 可选推荐，若内网 PyPI 有提供
```

---

## 初始化、配置与接入 `opencode`

```bash
opencode-kb init --kb-root D:/my-kb        # Linux 替换为 ~/my-kb
```

通过环境变量（推荐，优先级高于 YAML）或 `kb_config.yaml` 配置内网模型：
- `KB_ROOT`：知识库目录
- `LLM_BASE_URL`：内网 OpenAI 兼容接口地址
- `DEEPSEEK_API_KEY`（或 `LLM_API_KEY`）：接口密钥
- `LLM_MODEL`：默认 `DeepSeek-V4.1-Flash-1017`
- 可选向量检索：`EMBEDDING_API_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`

将 [opencode.json.example](opencode.json.example) 与 [AGENTS.md.example](AGENTS.md.example) 合并至 `~/.config/opencode/` 即可开箱协同。

---

## 日常 CLI 命令

```bash
# 增量入库 raw/ 或指定目录（SHA-256 跳过未变更文件）
opencode-kb ingest --kb-root D:/my-kb

# 添加内网专有名词到分词词典（热生效）
opencode-kb add-term "微通道热解耦" "DeepSeekV4" --kb-root D:/my-kb

# 检索（支持主题、标签、仅搜笔记与额外同义词）
opencode-kb search "内存溢出" --tag oom --notes-only --extra OOM --kb-root D:/my-kb

# 新增或追加一条个人经验笔记
opencode-kb save-note --kb-root D:/my-kb --title "K8s OOM排查" --topic "运维" --tags "k8s,oom" --content "..."
opencode-kb save-note --kb-root D:/my-kb --title "K8s OOM排查" --topic "运维" --append --content "补充 cgroup v2 核对步骤"

# 浏览条目、Wiki 与健康诊断
opencode-kb list --topic "运维" --kb-root D:/my-kb
opencode-kb wiki TAGS --kb-root D:/my-kb
opencode-kb doctor --check-llm --kb-root D:/my-kb

# 删除指定条目 / 清理失效孤儿记录 / 从 Markdown 重建索引
opencode-kb delete <doc_id> --delete-files --kb-root D:/my-kb
opencode-kb prune --kb-root D:/my-kb
opencode-kb rebuild --kb-root D:/my-kb
```

---

## 暴露给 `opencode` 的 8 个 MCP 工具

- `kb_browse_wiki(topic?, max_chars=25000)`：浏览 `INDEX.md`、`TAGS.md`（传 `'TAGS'`）或指定主题页
- `kb_search(query, extra_terms?, topic?, tag?, only_notes=False, top_k=8, rerank=True)`：4 路加权混合检索 + 零命中自扩展 + Listwise 精排
- `kb_read_doc(doc_id, section?, max_chars=30000)`：读取整篇或按章节切片原文及关联图片路径
- `kb_save_note(title, content, topic="经验沉淀", tags?, mode="overwrite")`：保存或追加（`mode="append"`）经验笔记
- `kb_ingest(path?, force=False)`：增量解析并入库文件/目录
- `kb_list_docs(topic?, tag?, only_notes=False, limit=50)`：按条件列出文档/笔记元数据
- `kb_delete(doc_id, delete_files=False)`：删除指定文档或笔记记录（可选同步清理文件）
- `kb_status()`：查看知识库统计、向量状态与失败记录
