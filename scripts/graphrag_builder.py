#!/usr/bin/env python3
"""
GraphRAG 构建脚本 - 平板方案（JSON 存储版）
Embedding: Qwen (DashScope) text-embedding-v4
LLM: DeepSeek flash（并发提取）
存储: JSON 文件（避免 SQLite 问题）
"""

import os
import sys
import json
import glob
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from pathlib import Path
from datetime import datetime

# API Keys - 从 .env 文件加载
def load_env():
    workspace = "/home/ubuntu/.openclaw/workspace"
    env_path = os.path.join(workspace, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                if "=" in line and not line.startswith("#"):
                    key, value = line.strip().split("=", 1)
                    os.environ[key] = value

load_env()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# 路径配置
WORKSPACE = "/home/ubuntu/.openclaw/workspace"
DATA_DIR = os.path.join(WORKSPACE, "downloads")
KG_DIR = os.path.join(WORKSPACE, "graphrag_kb")
PROGRESS_FILE = os.path.join(KG_DIR, "progress.json")

# 确保目录存在
os.makedirs(KG_DIR, exist_ok=True)


def load_progress():
    """加载进度"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "completed_docs": [],
        "chunks": [],
        "entities": [],
        "relations": []
    }


def save_progress(progress):
    """保存进度到文件（使用临时文件避免并发问题）"""
    import tempfile
    import shutil
    try:
        # 1. 如果文件已存在，先创建备份
        if os.path.exists(PROGRESS_FILE):
            backup_path = PROGRESS_FILE + ".backup"
            shutil.copy2(PROGRESS_FILE, backup_path)

        # 2. 写入临时文件
        fd, temp_path = tempfile.mkstemp(dir=KG_DIR, suffix='.json')
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(progress, f, ensure_ascii=False, indent=2)

        # 3. 原子替换
        os.replace(temp_path, PROGRESS_FILE)

        # 4. 验证写入成功
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                json.load(f)
        except:
            # 验证失败，恢复备份
            if os.path.exists(backup_path):
                shutil.copy2(backup_path, PROGRESS_FILE)
            raise

    except Exception as e:
        print(f" 警告: 保存进度失败: {e}")


def chunk_text(text, max_chunk_chars=2000):
    """
    语义分块 v2 —— 按 Markdown 标题层级分节，超长回退切割
    
    策略：
    1. 先按 ## 一级标题分节（自然语义边界）
    2. 若某节超过 max_chunk_chars，按 ### 二级标题再分
    3. 若仍超过 max_chunk_chars，按 \\n\\n 段落切割
    4. 最终超过 max_chunk_chars 的段落才用字符切割
    
    每个 chunk 携带 section_path 元数据：章节路径标签
    """
    import re
    
    # Step 1: 按 ## 标题分节（包含标题行本身）
    sections = re.split(r'\n(?=## )', text)
    
    chunks = []
    
    for section in sections:
        if len(section.strip()) < 50:
            continue
        
        # 提取当前节的标题路径
        h2_match = re.match(r'## (.+)', section)
        h2_title = h2_match.group(1).strip() if h2_match else "前言"
        h2_title = re.sub(r'[\*\[\]]', '', h2_title)  # 去掉 Markdown 格式字符
        
        # Step 2: 按 ### 二级标题再分
        subsections = re.split(r'\n(?=### )', section)
        
        for sub in subsections:
            if len(sub.strip()) < 50:
                continue
            
            h3_match = re.match(r'### (.+)', sub)
            h3_title = h3_match.group(1).strip() if h3_match else None
            if h3_title:
                h3_title = re.sub(r'[\*\[\]]', '', h3_title)
            
            section_path = f"{h2_title}"
            if h3_title:
                section_path += f" > {h3_title}"
            
            # Step 3: 如果这一节不超过阈值，直接作为一个 chunk
            if len(sub) <= max_chunk_chars:
                chunks.append({
                    "text": sub.strip(),
                    "section_path": section_path
                })
                continue
            
            # Step 4: 超长 → 按段落（空行）切割
            paragraphs = re.split(r'\n\n+', sub)
            para_chunks = []
            current = ""
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # 如果当前累积 + 这个段落不超限，合并
                if current and len(current) + len(para) + 2 <= max_chunk_chars:
                    current += "\n\n" + para
                elif current:
                    # 当前累积满了，先保存
                    para_chunks.append(current)
                    # 检查单个段落是否超过阈值
                    if len(para) > max_chunk_chars:
                        # Step 5: 段落也超长 → 字符切割
                        start = 0
                        while start < len(para):
                            end = min(start + max_chunk_chars, len(para))
                            piece = para[start:end].strip()
                            if len(piece) > 50:
                                para_chunks.append(piece)
                            start = end
                    else:
                        current = para
                else:
                    if len(para) > max_chunk_chars:
                        start = 0
                        while start < len(para):
                            end = min(start + max_chunk_chars, len(para))
                            piece = para[start:end].strip()
                            if len(piece) > 50:
                                para_chunks.append(piece)
                            start = end
                    else:
                        current = para
            
            if current and len(current) > 50:
                para_chunks.append(current)
            
            for pc in para_chunks:
                chunks.append({
                    "text": pc,
                    "section_path": section_path
                })
    
    # 返回格式兼容旧版：list of dicts with text/section_path
    return chunks


def chunk_text_flat(text, max_chunk_chars=2000):
    """兼容旧版调用——只返回文本列表"""
    return [c["text"] for c in chunk_text(text, max_chunk_chars)]


def call_qwen_embedding(texts):
    """调用 Qwen Embedding API"""
    import requests

    url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json"
    }

    all_embeddings = []
    for i in range(0, len(texts), 10):
        batch = texts[i:i+10]
        payload = {
            "model": "text-embedding-v4",
            "input": {"texts": batch},
            "parameters": {"text_type": "document"}
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()

            embeddings = data["output"]["embeddings"]
            for emb in embeddings:
                all_embeddings.append(emb["embedding"])

            time.sleep(0.5)  # Embedding API 等待时间
        except Exception as e:
            print(f" Embedding API 错误: {e}")
            all_embeddings.extend([[0.0] * 1024] * len(batch))

    return all_embeddings


def call_deepseek_extract(text):
    """调用 DeepSeek 提取实体和关系"""
    import requests

    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }

    prompt = f"""从以下学术文本中提取关键实体和它们之间的关系。

## 提取要求

### 1. 实体提取
- 提取文本中出现的所有重要学术概念、人物、著作、学派、理论、方法、事件、机构、时期
- 实体名称必须简洁，不要包含描述性短语
- 例如："阿尔都塞"（正确），"阿尔都塞的意识形态理论"（错误，应拆分为"阿尔都塞"和"意识形态理论"）
- 著作名用书名号，如"《保卫马克思》"
- 如果文本提到"阿尔都塞的意识形态理论"，应提取两个实体："阿尔都塞"和"意识形态理论"

### 2. 关系提取
- 关系必须连接两个独立的实体
- 主体和客体必须是已提取的实体名称
- 谓词从以下列表中选择：**提出、发展、影响、继承、著作、引用、批判、对立、决裂、论争、比较、区分、联系、属于**
- 避免复合关系

### 3. 关系类型的关键区分
这是最重要的部分——左翼理论的核心特征不是线性传承，而是理论间的内部张力和斗争：

**"批判" vs "对立"**：
- "批判"：在同一个范式内部指出错误或不足（例：吉拉斯对苏联官僚的批判）
- "对立"：两种理论在核心命题上根本分歧，属于不同范式，不可调和（例：吉拉斯 vs 克里夫——官僚是天主教式新阶级还是集体资本家）
- 如果文本明确说"两者分歧在于……"、"X 的本质不同于 Y"、"X 走的是完全不同的道路"，用"对立"而非"批判"

**"决裂"**：
- 同一人物/学派在某个时刻与过去的自己断开了，理论转向是根本性的而非渐进的发展
- 例：列宁 1917年与第二国际决裂、阿尔都塞晚期与经典结构主义自我决裂
- 如果文本提到"转向"、"推翻了自己之前的主张"、"从X转向Y"，用"决裂"而非"发展"

**"论争"**：
- 多派围绕同一个问题持续争辩，不是单向批判而是多次往返的交锋
- 例：西方左翼四大派关于苏联性质的论争、中苏论战
- 如果文本描述的是"争论"、"论战"、"争议"、"各派的回答不同"，用"论争"

### 4. 跨文档关联
- 如果文本提到某理论家受到另一理论家影响，必须提取这种关系
- 例如："伊格尔顿将康德与阿尔都塞的意识形态理论联系起来"应提取：
  - 实体：伊格尔顿、康德、阿尔都塞、意识形态理论
  - 关系：伊格尔顿 --[联系]--> 康德；伊格尔顿 --[引用]--> 阿尔都塞

## 输出格式
严格使用以下 JSON 格式：
{{
    "entities": [
        {{"name": "实体名称", "type": "实体类型"}}
    ],
    "relations": [
        {{"subject": "主体", "predicate": "关系", "object": "客体"}}
    ]
}}

实体类型只能是: 人物, 概念, 著作, 学派, 理论, 方法, 事件, 机构, 时期
如果文本太短没有有效信息，返回 {{{{}}"entities": [], "relations": []}}

## 文本
{text[:2000]}
"""

    payload = {
        "model": "deepseek-v4-flash",
        "messages": [
            {"role": "system", "content": "你是一个专业的学术文本分析助手。请只输出纯JSON，不要任何其他文字。"},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 800,
        "temperature": 0.1
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"].get("content", "").strip()

        # 如果 content 为空，尝试 reasoning_content
        if not content:
            reasoning = data["choices"][0]["message"].get("reasoning_content", "")
            import re
            json_match = re.search(r'(\{{.*\}})', reasoning, re.DOTALL)
            if json_match:
                content = json_match.group(1)

        # 清理 markdown
        if content.startswith("```"):
            lines = content.split("\n")
            cleaned = []
            in_json = False
            for line in lines:
                if line.startswith("```"):
                    in_json = not in_json
                    continue
                if in_json or ("{" in line):
                    cleaned.append(line)
            content = "\n".join(cleaned)

        try:
            result = json.loads(content)
            return result
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                try:
                    return json.loads(content[start:end+1])
                except:
                    pass
            return {"entities": [], "relations": []}

    except Exception as e:
        print(f" LLM API 错误: {str(e)[:50]}")
        return {"entities": [], "relations": []}


# 不再使用白名单——所有 documents/ 下的文件都进入知识图谱

def build_knowledge_graph():
    """构建知识图谱"""
    print("="*60)
    print("GraphRAG 构建开始")
    print("="*60)

    # 加载进度
    progress = load_progress()
    completed_docs = set(progress["completed_docs"])

    # 收集文档（不再过滤——所有 documents/ 下的文件都处理）
    documents = []
    for ext in [".md", ".txt"]:
        pattern = os.path.join(DATA_DIR, f"*{ext}")
        documents.extend(glob.glob(pattern))
    
    documents = sorted(documents)

    print(f"\n找到 {len(documents)} 个文档")
    print(f"已完成: {len(completed_docs)} 个")

    total_entities = len(progress["entities"])
    total_relations = len(progress["relations"])

    for doc_idx, filepath in enumerate(documents, 1):
        filename = os.path.basename(filepath)

        # 跳过已完成的文档
        if filename in completed_docs:
            print(f"\n[{doc_idx}/{len(documents)}] ⏭️ 跳过 (已完成): {filename}")
            continue

        print(f"\n[{doc_idx}/{len(documents)}] 处理: {filename}")

        # 读取文档
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            print(f" 读取失败: {e}")
            continue

        # 分块（语义分块 v2）
        structured_chunks = chunk_text(content)
        total_chunks = len(structured_chunks)
        print(f" 分块: {total_chunks} 个")

        # 分批获取 embedding（每批 20 个，避免内存峰值过大）
        BATCH_SIZE = 20
        chunk_texts = [c["text"] for c in structured_chunks]
        all_embeddings = []
        for batch_start in range(0, total_chunks, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_chunks)
            batch = chunk_texts[batch_start:batch_end]
            print(f" 获取 embeddings {batch_start+1}-{batch_end}/{total_chunks}...", flush=True)
            batch_embs = call_qwen_embedding(batch)
            all_embeddings.extend(batch_embs)

        # 临时累积器，文档处理完一次性写入 progress.json
        doc_chunks = []
        doc_entities = {}
        doc_relations = []
        
        # 构建已有实体名集合（加速查重）
        existing_entity_names = {e["name"] for e in progress["entities"]}

        # 处理每个块——先用 ThreadPoolExecutor 并发提取
        # 并发数：实测 20 并发无限流，速度 2.2 块/s（对比串行 0.33 块/s）
        EXTRACT_WORKERS = 20
        print(f" 并发提取中 ({EXTRACT_WORKERS} workers)...", flush=True)
        
        # 构建结果容器，保留块的顺序
        extract_results = [None] * total_chunks
        
        def extract_one(args):
            """单个块的提取任务（线程安全）"""
            i, chunk_data, embedding = args
            chunk_text_content = chunk_data["text"]
            section_path = chunk_data["section_path"]
            chunk_id = len(progress["chunks"]) + i
            
            try:
                result = call_deepseek_extract(chunk_text_content)
                entities = result.get("entities", [])
                relations = result.get("relations", [])
            except Exception as e:
                print(f" 块 {i+1} 提取失败: {e}")
                entities, relations = [], []
            
            return {
                "i": i,
                "chunk_data": chunk_data,
                "embedding": embedding,
                "entities": entities,
                "relations": relations,
                "size": len(chunk_text_content)
            }
        
        # 并发提交（先存 chunk 基础数据，再提取）
        chunk_base_id = len(progress["chunks"])
        tasks = [(i, structured_chunks[i], all_embeddings[i]) for i in range(total_chunks)]
        
        completed = 0
        with ThreadPoolExecutor(max_workers=EXTRACT_WORKERS) as pool:
            futures = {pool.submit(extract_one, task): task for task in tasks}
            for future in as_completed(futures):
                res = future.result()
                extract_results[res["i"]] = res
                completed += 1
                if completed % 5 == 0 or completed == total_chunks:
                    total_extracted_entities = sum(len(r.get("entities", [])) for r in extract_results if r)
                    total_extracted_relations = sum(len(r.get("relations", [])) for r in extract_results if r)
                    print(f"  [{completed}/{total_chunks}] {total_extracted_entities} 实体, {total_extracted_relations} 关系")
        
        # 按原始顺序写入结果
        for i, res in enumerate(extract_results):
            if res is None:
                continue
            chunk_data = res["chunk_data"]
            embedding = res["embedding"]
            entities = res["entities"]
            relations = res["relations"]
            section_path = chunk_data["section_path"]
            chunk_text_content = chunk_data["text"]
            chunk_id = chunk_base_id + i
            
            doc_chunks.append({
                "id": chunk_id,
                "doc": filename,
                "section": section_path,
                "index": i,
                "content": chunk_text_content[:300],
                "embedding": embedding
            })
            
            # 累积实体（去重）
            for entity in entities:
                name = str(entity.get("name", "")).strip()
                type_ = str(entity.get("type", "概念")).strip()
                if name and name not in existing_entity_names and name not in doc_entities:
                    doc_entities[name] = {"name": name, "type": type_}

            # 累积关系
            for rel in relations:
                if not isinstance(rel, dict):
                    continue
                subject = str(rel.get("subject") or "").strip()
                predicate = str(rel.get("predicate") or "").strip()
                obj = str(rel.get("object") or "").strip()
                if subject and predicate and obj:
                    doc_relations.append({
                        "subject": subject,
                        "predicate": predicate,
                        "object": obj,
                        "chunk_id": chunk_id
                    })

        # 文档处理完毕，一次性写入 progress.json
        progress["chunks"].extend(doc_chunks)
        for entity in doc_entities.values():
            progress["entities"].append(entity)
            existing_entity_names.add(entity["name"])
        progress["relations"].extend(doc_relations)
        progress["completed_docs"].append(filename)

        total_entities += len(doc_entities)
        total_relations += len(doc_relations)
        save_progress(progress)
        
        # 释放临时数据
        del doc_chunks, doc_entities, doc_relations, existing_entity_names

        # 文档完成
        print(f" ✅ {filename} 完成 (累计: {total_entities} 实体, {total_relations} 关系)")

    # 最终保存
    print(f"\n{'='*60}")
    print("GraphRAG 构建完成!")
    print(f"{'='*60}")
    print(f"实体: {total_entities}")
    print(f"关系: {total_relations}")
    print(f"文本块: {len(progress['chunks'])}")
    print(f"进度文件: {PROGRESS_FILE}")


if __name__ == "__main__":
    if not DASHSCOPE_API_KEY or not DEEPSEEK_API_KEY:
        print(f"错误: API key 未设置")
        print(f"DASHSCOPE_API_KEY: {'已设置' if DASHSCOPE_API_KEY else '未设置'}")
        print(f"DEEPSEEK_API_KEY: {'已设置' if DEEPSEEK_API_KEY else '未设置'}")
        sys.exit(1)

    build_knowledge_graph()
