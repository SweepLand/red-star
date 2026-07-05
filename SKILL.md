---
name: red-star
description: "赤星：社科理论GraphRAG重型知识库。FAISS语义检索+NetworkX图遍历+元数据过滤，服务于马克思主义传统与批判理论。"
---

# 赤星（Red Star）

左翼社科理论重型知识库。FAISS 向量索引 + NetworkX 图数据库 + JSON 元数据。

## 架构

```
graphrag_kb/
  progress.json   原始数据（实体、关系、chunk）——向后兼容
  faiss.index     FAISS 向量索引（1541 向量 × 1024 维）
  faiss_meta.pkl  chunk 元数据（doc/section/content）
  graph.graphml   NetworkX 有向图（772 节点 / 543 边）
```

## 检索模式

### 语义检索（FAISS）

```python
import faiss, pickle, numpy as np
index = faiss.read_index("graphrag_kb/faiss.index")
with open("graphrag_kb/faiss_meta.pkl", "rb") as f:
    meta = pickle.load(f)
# query_vector 从 DashScope embedding API 获取
D, I = index.search(query_vector.reshape(1,-1), top_k=5)
results = [meta[i] for i in I[0]]
```

### 图遍历（NetworkX）

```python
import networkx as nx
G = nx.read_graphml("graphrag_kb/graph.graphml")
# 找 A→B 之间的所有概念路径（≤N 跳）
paths = nx.all_simple_paths(G, "阿尔都塞", "意识形态", cutoff=3)
# 找某实体的所有关系
relations = list(G.edges("阿尔都塞", data=True))
```

### 混合检索

语义搜索 + 图遍历 + 元数据过滤可组合使用。检索流程：
1. FAISS 获取语义最相关的 top-K chunk
2. 从 chunk 元数据提取涉及的实体名
3. NetworkX 图遍历展开这些实体的概念关系
4. 按元数据过滤（文档来源、章节路径）

## 知识库状态

- 文献数：27 份
- 实体：772 / 关系：543（14 个谓词，含对立/决裂/论争）
- 文本块：1541（语义按标题层级切分，非机械字符切割）
- 构建方式：`graphrag_builder.py` 从 documents/ 下 .md 文件提取
- 升级脚本：`scripts/upgrade_kg.py`（从 progress.json 构建 FAISS + NetworkX）

## 谓词体系（14 个）

`提出` `批判` `发展` `对立` `决裂` `论争` `影响` `引用` `著作` `属于` `区分` `联系` `构成` `应用`

## 嵌入 & 提取

- Embedding: Qwen text-embedding-v4 (DashScope)
- 实体关系提取: DeepSeek Flash (20 并发)
- 分块: `chunk_text()` 按 Markdown 标题层级语义分块

## 依赖

```
faiss-cpu  networkx  numpy  pickle
```

全部本地计算，零新增 API 调用。

## 注意事项

- `progress.json` 是主数据源，FAISS/GraphML 是从它派生的索引
- 新增文档后运行 `graphrag_builder.py` 做增量构建，再运行 `scripts/upgrade_kg.py` 重建索引
- `faiss.index` 不可跨架构迁移（x86 vs ARM），需在同一台机器上重建
- 全量重建务必走 sessions_spawn 子进程，不在当前会话 block
