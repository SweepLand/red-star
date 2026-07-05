# 赤星（Red Star）

一个面向社科理论研究的 GraphRAG 重型知识库构建工具链。FAISS 语义检索 + NetworkX 图遍历 + 元数据过滤。

## 它是做什么的

赤星帮你把你自己收集的社科文献（.md 文件）自动提取为结构化知识库：
- 用大模型提取每篇文献中的核心概念（实体）和它们之间的关系（关系三元组）
- 用向量嵌入做语义索引，实现毫秒级概念检索
- 用图数据库构建概念关系网络，支持多跳推理（"从 A 概念出发，经过哪些中介概念，能走到 B 概念"）

## 快速开始

### 1. 安装依赖

```bash
pip install faiss-cpu networkx numpy requests
```

### 2. 配置 API Key

创建 `.env` 文件：

```
DASHSCOPE_API_KEY=你的阿里云DashScope Key
DEEPSEEK_API_KEY=你的DeepSeek API Key
```

- DashScope：用于生成文本向量（text-embedding-v4），费用极低
- DeepSeek：用于提取实体和关系，推荐用 Flash（2元/百万tokens），便宜够用

### 3. 准备文献

将所有社科文献（论文、著作章节、手册）以 Markdown（.md）格式放入 `documents/` 目录。

**重要：文献预处理建议**

赤星不是简单的关键词匹配工具。为了让它最大限度地"消化"文献内容，建议对原始文献做预处理：

- **结构化**：使用 Markdown 标题层级（# → ## → ###）组织文献内容，赤星会按标题层级做语义分块，而不是机械切割
- **概念浓度**：如果原始文献是叙述性散文而非概念密集的学术文本，考虑预先提取核心论点和概念段落
- **去噪**：移除目录页、版权声明、参考文献列表等非分析性内容
- **语言**：支持中文和英文

参考做法：我们先用大模型辅助将原始 PDF/扫描件重组为按概念模块组织的 Markdown 手册，再放入 `documents/` 交给赤星构建。

### 4. 构建知识库

```bash
python graphrag_builder.py
```

脚本会：
1. 扫描 `documents/` 下所有 .md 文件
2. 按标题层级做语义分块
3. 调用 DashScope 生成每个块的向量嵌入
4. 调用 DeepSeek 提取实体（概念）和关系（三元组）
5. 保存到 `graphrag_kb/progress.json`

**注意**：构建过程消耗 API token。27 份社科文献的全量构建约需 10 分钟（20 并发）和 ~8 元 Flash API 费用。

### 5. 升级到重型索引

```bash
python scripts/upgrade_kg.py
```

从 progress.json 生成 FAISS 向量索引和 NetworkX 图数据库。

## 知识库结构

```
graphrag_kb/
  progress.json      # 主数据（实体、关系、文本块）
  faiss.index        # FAISS 向量索引
  faiss_meta.pkl     # 文本块元数据
  graph.graphml      # NetworkX 有向图
```

## 检索示例

### 语义搜索（FAISS）

```python
import faiss, pickle, numpy as np

index = faiss.read_index("graphrag_kb/faiss.index")
with open("graphrag_kb/faiss_meta.pkl", "rb") as f:
    meta = pickle.load(f)

# query_vector: 通过 DashScope embedding API 获取的查询向量
D, I = index.search(query_vector.reshape(1, -1), top_k=5)
results = [meta[i] for i in I[0]]
```

### 图遍历（NetworkX）

```python
import networkx as nx

G = nx.read_graphml("graphrag_kb/graph.graphml")

# 找两个概念之间的所有路径（≤3跳）
paths = nx.all_simple_paths(G, "阿尔都塞", "意识形态", cutoff=3)

# 查看某个实体的所有关系
relations = list(G.edges("阿尔都塞", data=True))
```

### 混合检索

1. FAISS 获取语义最相关的 top-K 文本块
2. 从块元数据提取涉及的实体名
3. NetworkX 图遍历展开这些实体的概念关系
4. 按元数据过滤（文档来源、章节路径）

## 关系谓词体系（14 个）

| 谓词 | 含义 |
|------|------|
| `提出` | 首创某个概念或理论 |
| `批判` | 范式内商榷 |
| `对立` | 范式不兼容 |
| `决裂` | 同一理论家的自我逆转 |
| `论争` | 多派持续的往返辩论 |
| `发展` | 渐进变化 |
| `影响` | 思想传承 |
| `引用` | 直接引用 |
| `著作` | 著作文本 |
| `属于` | 归属/成员关系 |
| `区分` | 概念辨析 |
| `联系` | 一般关联 |
| `构成` | 组成部分 |
| `应用` | 理论应用 |

我们保留了 `对立`、`决裂`、`论争` 等带有理论立场色彩的谓词——这是赤星作为左翼社科研工具的自觉选择。

## 性能

| 指标 | JSON 方案 | 赤星重型版 | 提升 |
|------|----------|-----------|------|
| 向量检索（1541块）| ~1000ms | ~0.2ms | ~5000x |
| 图多跳推理 | 不支持 | ~2ms | ∞ |

## 许可与立场

MIT License。工具开源，知识库数据私有。

赤星不是价值中立的。它服务于批判理论、马克思主义传统和左翼社会科学研究。我们不对新自由主义政策做"balanced"的两面分析，不假装社会科学是价值无涉的。如果你用赤星做研究，我们希望它能帮助你更清晰地看到权力结构的运作机制。
