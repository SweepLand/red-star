#!/usr/bin/env python3
"""
GraphRAG 重型知识库升级脚本
- FAISS 向量索引（替代 JSON 全表遍历）
- NetworkX 图数据库（替代 JSON 三元组列表遍历）
- 混合检索（向量相似度 + 图遍历 + 元数据过滤）

从 progress.json 导入现有数据，不重新提取。
"""

import os
import sys
import json
import pickle
import numpy as np
import networkx as nx
from pathlib import Path
from datetime import datetime

# 路径
WORKSPACE = "/home/ubuntu/.openclaw/workspace"
KG_DIR = os.path.join(WORKSPACE, "graphrag_kb")
PROGRESS_FILE = os.path.join(KG_DIR, "progress.json")
FAISS_INDEX_FILE = os.path.join(KG_DIR, "faiss.index")
FAISS_META_FILE = os.path.join(KG_DIR, "faiss_meta.pkl")
GRAPH_FILE = os.path.join(KG_DIR, "graph.graphml")

# 导入 faiss
try:
    import faiss
except ImportError:
    print("请先安装: pip install faiss-cpu")
    sys.exit(1)


def load_progress():
    """加载现有知识库"""
    if not os.path.exists(PROGRESS_FILE):
        print(f"错误: {PROGRESS_FILE} 不存在，请先运行 graphrag_builder.py")
        sys.exit(1)
    with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def build_faiss_index(progress):
    """构建 FAISS 向量索引"""
    chunks = progress.get("chunks", [])
    if not chunks:
        print("没有 chunk 数据")
        return

    print(f"构建 FAISS 索引: {len(chunks)} 个向量...")

    # 提取所有 embedding 向量
    embeddings = []
    for chunk in chunks:
        emb = chunk.get("embedding", [])
        if emb:
            embeddings.append(emb)
        else:
            embeddings.append([0.0] * 1024)  # 占位

    embeddings_np = np.array(embeddings, dtype=np.float32)

    # 归一化（余弦相似度）
    norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings_np = embeddings_np / norms

    dim = embeddings_np.shape[1]  # 1024

    # 创建 IndexFlatIP（内积 = 余弦相似度 after 归一化）
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings_np)

    # 保存
    faiss.write_index(index, FAISS_INDEX_FILE)
    print(f"  ✅ 索引已保存: {FAISS_INDEX_FILE} ({index.ntotal} 向量)")

    # 保存元数据（chunk id -> chunk 信息映射）
    meta = []
    for chunk in chunks:
        meta.append({
            "chunk_id": chunk["id"],
            "doc": chunk.get("doc", ""),
            "section": chunk.get("section", ""),
            "content": chunk.get("content", "")
        })

    with open(FAISS_META_FILE, "wb") as f:
        pickle.dump(meta, f)
    print(f"  ✅ 元数据已保存: {FAISS_META_FILE} ({len(meta)} 条)")


def build_graph(progress):
    """构建 NetworkX 图数据库"""
    entities = progress.get("entities", [])
    relations = progress.get("relations", [])

    print(f"构建知识图谱: {len(entities)} 实体, {len(relations)} 关系...")

    G = nx.DiGraph()

    # 添加实体节点
    for entity in entities:
        name = entity["name"]
        type_ = entity.get("type", "概念")
        G.add_node(name, type=type_)

    # 添加关系边
    for rel in relations:
        subject = rel["subject"]
        predicate = rel["predicate"]
        obj = rel["object"]
        chunk_id = rel.get("chunk_id", -1)
        # 只添加两端都在实体列表里的
        if G.has_node(subject) and G.has_node(obj):
            G.add_edge(subject, obj, predicate=predicate, chunk_id=chunk_id)

    # 保存为 GraphML
    nx.write_graphml(G, GRAPH_FILE)
    print(f"  ✅ 图谱已保存: {GRAPH_FILE}")
    print(f"     节点: {G.number_of_nodes()}, 边: {G.number_of_edges()}")

    # 统计谓词分布
    pred_counts = {}
    for _, _, data in G.edges(data=True):
        p = data.get("predicate", "未知")
        pred_counts[p] = pred_counts.get(p, 0) + 1

    print("  谓词分布:")
    for p, c in sorted(pred_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"    {p}: {c}")

    return G


def main():
    print("=" * 60)
    print("GraphRAG 重型知识库升级")
    print("=" * 60)

    # 1. 加载现有数据
    print("\n📦 加载 progress.json...")
    progress = load_progress()
    print(f"   实体: {len(progress['entities'])}, 关系: {len(progress['relations'])}, 块: {len(progress['chunks'])}")

    # 2. 构建 FAISS 索引
    print("\n🔍 步骤 1/2: 构建 FAISS 向量索引...")
    build_faiss_index(progress)

    # 3. 构建图数据库
    print("\n🕸️ 步骤 2/2: 构建 NetworkX 图数据库...")
    build_graph(progress)

    print("\n" + "=" * 60)
    print("✅ 升级完成！")
    print("=" * 60)
    print(f"  - FAISS 索引: {FAISS_INDEX_FILE}")
    print(f"  - 图数据库:   {GRAPH_FILE}")
    print(f"  - 原数据不变:  {PROGRESS_FILE} (保留兼容)")


if __name__ == "__main__":
    main()
