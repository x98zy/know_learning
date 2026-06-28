## Knowhere 检索逻辑

#### 系统总的检索方式

- 小语料库检索（当前用户当前namespace小的所有chunk总数小于用户指定检索的top_k）
- 智能检索

#### 小语料检索逻辑

![image-20260628134615841](C:\Users\15809\AppData\Roaming\Typora\typora-user-images\image-20260628134615841.png)

小语料检索代码

```python
async def _try_run_small_corpus_route(
    context: RetrievalRouteContext,
) -> RetrievalRouteOutcome | None:
    try:
        total_chunk_count = await count_scoped_chunks(
            context.db,
            user_id=context.user_id,
            namespace=context.namespace,
            exclude_document_ids=context.exclude_document_ids,
            allowed_chunk_types=context.allowed_chunk_types,
        )
    except Exception as exc:
        logger.warning(
            f"Failed to count scoped chunks, skipping small corpus optimization: {exc}"
        )
        total_chunk_count = context.top_k + 1

    logger.info(f"\n  Total chunks in scope: {total_chunk_count}")
    if total_chunk_count > context.top_k:
        return None

    logger.info(
        f"  Small corpus optimization: {total_chunk_count} chunks "
        f"<= top_k={context.top_k}, returning all"
    )
    all_rows = await load_all_scoped_chunks(
        context.db,
        user_id=context.user_id,
        namespace=context.namespace,
        exclude_document_ids=context.exclude_document_ids,
        exclude_sections=context.exclude_sections,
        allowed_chunk_types=context.allowed_chunk_types,
        signal_paths=context.signal_paths or [],
        filter_mode=context.filter_mode,
    )
    logger.info(
        f"  small_corpus load: loaded={len(all_rows)} rows after signal/exclude filters"
    )
    assembled_rows = await assemble_retrieval_results(
        db=context.db,
        rows=all_rows,
        exclude_document_ids=context.exclude_document_ids,
        exclude_sections=context.exclude_sections,
        allowed_chunk_types=context.allowed_chunk_types,
    )
    results = [attach_citation(row) for row in assembled_rows]
    response = {
        "namespace": context.namespace,
        "query": context.query,
        "router_used": "small_corpus_all",
        "evidence_text": render_legacy_evidence_text(results),
        "answer_text": "",
        "results": results,
    }
    return RetrievalRouteOutcome(
        response=response,
        hit_stats_results=results,
        completion_label="Small corpus",
        completion_count=len(results),
        completion_detail="results",
    )
```

#### 智能检索逻辑

##### **1.workflow编排（利用大模型将用户的查询拆解成多个子查询）**

可能用户的查询语句很复杂，例如用户查询的query是**比较 2024 年和 2025 年的财务报告中的营收数据**，那么这个时候需要调用大模型将这个查询分成多个步骤，例如上面这个查询大模型分析之后需要的查询步骤json如下

```json
{
  "reasoning_summary": "Query asks for comparison across two time periods. Decompose into two independent retrieve steps for 2024 and 2025 reports.",
  "steps": [
    {
      "id": "s1",
      "sub_query": "2024年财务报告中的营收数据",
      "step_kind": "retrieve",
      "depends_on": [],
      "output_role": "final_part",
      "top_k": 5
    },
    {
      "id": "s2",
      "sub_query": "2025年财务报告中的营收数据",
      "step_kind": "retrieve",
      "depends_on": [],
      "output_role": "final_part",
      "top_k": 5
    }
  ],
  "final_strategy": "concat_final_parts"
}

```

大模型调用提示词如下

```
You are a retrieval workflow planner. Think step by step before answering.

User query: {query}
Document corpus inventory: {corpus_total_docs} docs / {corpus_total_chunks} chunks.
Wallet status: total_budget={total_budget} tokens (planner_used={planner_used}).

Decide whether the query needs decomposition into multiple sub-queries.
Most queries are single-step (return a 1-step plan with the original query).
Only decompose when:
  - The query asks for a comparison across distinct entities/time periods
  - The query asks for a derived computation that requires multiple facts
  - The query bundles 2+ independent informational asks

Hard constraints:
  - max_steps = {max_steps}
  - Each retrieve step costs ~{per_step_budget} tokens; do NOT plan more
    retrieve steps than the wallet can afford.
  - final_strategy must be concat_final_parts.
  - step_kind must be retrieve.
  - output_role must be final_part or intermediate.
  - KNOWHERE returns evidence only; do not plan answer synthesis steps.

Return ONLY a JSON object matching this schema (think first, then answer):
{
  "reasoning_summary": "<short summary, no hidden reasoning>",
  "steps": [
    {
      "id": "s1",
      "sub_query": "<sub-query or original query>",
      "step_kind": "retrieve",
      "depends_on": [],
      "output_role": "final_part",
      "top_k": 10
    }
  ],
  "final_strategy": "concat_final_parts"
}

IMPORTANT: 
1. "reasoning_summary" MUST be written in English; 
2. user query and sub-queries (if any) MUST remain in the user's original language.

```

如果上面大模型调用失败的话直接使用单步查询，最后每个step按照Phase 1 Discovery + Phase 2 Navigation + Phase 3 Evidence这个流程去执行检索

##### 2.底层pg数据库查询

query经过大模型的拆解分成了多个step，每个step并发运行调用，step调用的第一步就是从底层chunks表查出对应的记录，最后做rrf融合排名

```python

_SCOPED_CORPUS_CTE = """
WITH scoped_chunks AS (
    SELECT
        dc.id,
        dc.chunk_id,
        dc.document_id,
        dc.section_id,
        dc.chunk_type,
        dc.content,
        dc.file_path,
        dc.chunk_metadata,
        dc.job_result_id,
        dc.sort_order,
        dc.content_search_text,
        dc.content_search_tsv,
        dc.path_search_text,
        dc.path_search_tsv,
        dc.term_search_text,
        d.source_file_name,
        d.user_id,
        d.namespace,
        ds.section_path,
        jr.job_id
    FROM document_chunks dc
    JOIN documents d
        ON d.document_id = dc.document_id
        AND d.current_job_result_id = dc.job_result_id
    LEFT JOIN document_sections ds
        ON ds.section_id = dc.section_id
    JOIN job_results jr
        ON jr.id = dc.job_result_id
    WHERE d.user_id = :user_id
        AND d.namespace = :namespace
        AND d.status = 'active'
        {exclude_clause}
        {extra_filters}
)
"""
async def path_channel(
    db: AsyncSession,
    *,
    user_id: str,
    namespace: str,
    query: str,
    top_k: int,
    exclude_document_ids: list[str],
    exclude_sections: list[dict[str, str]],
    allowed_chunk_types: set[str] | None = None,
    signal_paths: list[str] | None = None,
    filter_mode: str = 'delete',
) -> list[dict[str, Any]]:
    """Path channel: BM25 over pre-tokenized path search text.

    This keeps the channel useful when vector search is unavailable. A future
    vector score can be fused on top of the returned BM25 score.
    """
    return await _bm25_channel(
        db,
        user_id=user_id,
        namespace=namespace,
        query=query,
        top_k=top_k,
        exclude_document_ids=exclude_document_ids,
        exclude_sections=exclude_sections,
        allowed_chunk_types=allowed_chunk_types,
        signal_paths=signal_paths,
        filter_mode=filter_mode,
        search_field="path_search_text",
    )


async def content_channel(
    db: AsyncSession,
    *,
    user_id: str,
    namespace: str,
    query: str,
    top_k: int,
    exclude_document_ids: list[str],
    exclude_sections: list[dict[str, str]],
    allowed_chunk_types: set[str] | None = None,
    signal_paths: list[str] | None = None,
    filter_mode: str = 'delete',
) -> list[dict[str, Any]]:
    """Content channel: BM25 over pre-tokenized content search text."""
    return await _bm25_channel(
        db,
        user_id=user_id,
        namespace=namespace,
        query=query,
        top_k=top_k,
        exclude_document_ids=exclude_document_ids,
        exclude_sections=exclude_sections,
        allowed_chunk_types=allowed_chunk_types,
        signal_paths=signal_paths,
        filter_mode=filter_mode,
        search_field="content_search_text",
    )


async def _bm25_channel(
    db: AsyncSession,
    *,
    user_id: str,
    namespace: str,
    query: str,
    top_k: int,
    exclude_document_ids: list[str],
    exclude_sections: list[dict[str, str]],
    allowed_chunk_types: set[str] | None,
    signal_paths: list[str] | None,
    filter_mode: str,
    search_field: str,
) -> list[dict[str, Any]]:
    if search_field not in {"content_search_text", "path_search_text"}:
        raise ValueError(f"Unsupported search_field: {search_field}")

    query_tokens = tokenize_query_for_ranker(query)
    if not query_tokens:
        return []

    exclude_clause = _build_exclude_clause(exclude_document_ids)
    extra_sql, extra_params = _build_extra_filters(
        allowed_chunk_types=allowed_chunk_types,
        signal_paths=signal_paths or [],
        filter_mode=filter_mode,
    )
    params = _build_base_params(
        user_id=user_id,
        namespace=namespace,
        exclude_document_ids=exclude_document_ids,
    )
    params.update(extra_params)

    sql = _SCOPED_CORPUS_CTE.format(exclude_clause=exclude_clause, extra_filters=extra_sql) + f"""
    SELECT sc.*
    FROM scoped_chunks sc
    WHERE COALESCE(sc.{search_field}, '') <> ''
    """

    result = await db.execute(text(sql), params)
    rows = [_row_to_dict(r) for r in result.all()]
    rows = _filter_excluded_sections(rows, exclude_sections)

    ranked_rows = rank_rows_by_bm25(rows, query_tokens, search_field=search_field)
    return ranked_rows[:top_k]

async def term_channel(
    db: AsyncSession,
    *,
    user_id: str,
    namespace: str,
    query: str,
    top_k: int,
    exclude_document_ids: list[str],
    exclude_sections: list[dict[str, str]],
    allowed_chunk_types: set[str] | None = None,
    signal_paths: list[str] | None = None,
    filter_mode: str = 'delete',
) -> list[dict[str, Any]]:
    """Term/grep channel: substring matching on term_search_text.

    Aligned with KB checkerboard_find() term channel (grep_search()):
    exact substring match on content + path, scoring by hit count.

    Note: top_k is already effective_recall_k from app_service.
    """
    query_lower = query.lower().strip()
    query_tokens = tokenize_query_for_ranker(query)
    if not query_lower or not query_tokens:
        return []

    exclude_clause = _build_exclude_clause(exclude_document_ids)
    extra_sql, extra_params = _build_extra_filters(
        allowed_chunk_types=allowed_chunk_types,
        signal_paths=signal_paths or [],
        filter_mode=filter_mode,
    )
    params = _build_base_params(
        user_id=user_id,
        namespace=namespace,
        exclude_document_ids=exclude_document_ids,
    )
    params.update(extra_params)

    ilike_conditions = []
    for i, unit in enumerate(query_tokens):
        param_key = f"unit_{i}"
        ilike_conditions.append(f"LOWER(sc.term_search_text) LIKE :{param_key}")
        params[param_key] = f"%{unit}%"

    if not ilike_conditions:
        ilike_conditions.append("LOWER(sc.term_search_text) LIKE :full_query")
        params["full_query"] = f"%{query_lower}%"

    where_clause = " OR ".join(ilike_conditions)
    sql = _SCOPED_CORPUS_CTE.format(exclude_clause=exclude_clause, extra_filters=extra_sql) + f"""
    SELECT sc.*
    FROM scoped_chunks sc
    WHERE sc.term_search_text IS NOT NULL
        AND ({where_clause})
    """

    result = await db.execute(text(sql), params)
    rows = [_row_to_dict(r) for r in result.all()]
    rows = _filter_excluded_sections(rows, exclude_sections)

    scored: list[dict[str, Any]] = []
    for row in rows:
        haystack = (row.get("term_search_text") or "").lower()
        if query_lower in haystack:
            row["score"] = 100.0
            scored.append(row)
        else:
            hit_count = sum(1 for u in query_tokens if u in haystack)
            if hit_count > 0:
                row["score"] = float(hit_count)
                scored.append(row)

    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:top_k]

```

其中content和path这两个channel查询出chunk之后做BM25相关性得分计算，term这个channel直接简单统计得分

BM25实现相关文档：[BM25](https://zhuanlan.zhihu.com/p/670322092)

##### 3.从知识图谱中获取相关文章

1. 构建一个全局的文件级的

#### 总体检索逻辑

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          检索请求入口                                        │
│                    POST /v1/retrieval { query, namespace, top_k }           │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 0: 缓存检查                                                             │
│ 数据源: Redis                                                               │
│ 命中 → 直接返回 │ 未命中 → 继续                                              │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ 未命中
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 1: 小语料检查                                                           │
│ 数据源: PostgreSQL `document_chunks`                                         │
│ SELECT count(*) FROM document_chunks WHERE namespace=...                     │
│ total_chunks ≤ top_k → 返回全部（跳过后续步骤）                                │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ total_chunks > top_k
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 2: 🟡 LLM 查询分解 (WorkflowOrchestrator)                                │
│ 数据源: PG documents (数量概况) + LLM                                        │
│ 输入: 用户 query                                                             │
│ 输出: Plan { steps: [{id, kind:"retrieve", query:"子查询"}] }                │
│                                                                              │
│ 简单查询 → 1 个 step                                                         │
│ 复杂查询 → 拆成多个并行 step (最多 RETRIEVAL_DECOMPOSITION_MAX_STEPS=5)       │
│                                                                              │
│ 每个 step 独立执行 ↓（并行度 = RETRIEVAL_WORKFLOW_PARALLEL_MAX=3）             │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
              ┌───────────┐                 ┌───────────┐
              │  Step 1   │                 │  Step 2   │
              │ Retrieval │                 │ Retrieval │
              │ Agent     │                 │ Agent     │
              └───────────┘                 └───────────┘
                    │                             │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 3: Phase 1 — 初始发现 (Discovery)                                        │
│                                                                              │
│ ┌─ 3a: 三通道 BM25 发现 ─────────────────────────────────────────────────┐  │
│ │ 数据源: PostgreSQL `document_chunks`                                      │  │
│ │ (无 LLM 调用)                                                            │  │
│ │                                                                          │  │
│ │ 用户 query 分词(jieba/blingfire)                                         │  │
│ │   │                                                                      │  │
│ │   ├── Content 通道 (权重 2.0)                                             │  │
│ │   │   查 PG: SELECT * FROM scoped_chunks WHERE content_search_text != '' │  │
│ │   │   排序: BM25Okapi over content_search_text                           │  │
│ │   │                                                                      │  │
│ │   ├── Path 通道 (权重 1.0)                                                │  │
│ │   │   查 PG: SELECT * FROM scoped_chunks WHERE path_search_text != ''    │  │
│ │   │   排序: BM25Okapi over path_search_text                              │  │
│ │   │                                                                      │  │
│ │   ├── Term 通道 (权重 1.5)                                                │  │
│ │   │   查 PG: SELECT * WHERE LOWER(term_search_text) LIKE '%token%'       │  │
│ │   │   排序: 精确子串=100, token命中=命中数                                │  │
│ │   │                                                                      │  │
│ │   └── RRF 融合 (k=60) + merge_same_section_rows                           │  │
│ │       → fused_rows (候选chunk列表, 按RRF分数排序)                          │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 3b: 🟡 KG 文档选择 ─────────────────────────────────────────────────────┐ │
│ │ 数据源: PostgreSQL `graph_nodes` + `graph_edges` + LLM                    │ │
│ │                                                                          │  │
│ │ ① 从 PG 读取知识图谱:                                                     │  │
│ │    build_knowledge_map_overview()                                        │  │
│ │    → 文档列表 + 关键词 + 交叉文档边                                        │  │
│ │                                                                          │  │
│ │ ② 注入 Discovery hints (步骤3a发现的相关章节路径)                           │  │
│ │                                                                          │  │
│ │ ③ 🟡 LLM 在 KG overview 基础上选择相关文档                                  │  │
│ │    prompt: FILE_SELECT_PROMPT                                            │  │
│ │    "以下是所有文档的列表、关键词和关系图，请选择与'{query}'相关的文档"           │  │
│ │    → selected_doc_ids = ["doc_xxx", "doc_yyy"]                           │  │
│ │                                                                          │  │
│ │ ④ 验证: 查 PG documents 确认选中文档存在并获取 job_result_id                 │  │
│ │                                                                          │  │
│ │ 如果没有文档被选中 → 返回 discovery-only 结果（只基于 BM25, 不做导航）         │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 4: Phase 2 — 文档导航 (DocumentNavigationRunner)                         │
│ 对每个选中文档逐个执行:                                                         │
│                                                                              │
│ ┌─ 4a: 🟡 LLM 查询意图分类 ────────────────────────────────────────────────┐ │
│ │ 输入: query                                                              │  │
│ │ prompt: "判断查询类型: DEEP_DIVE(深入细节) / MACRO_SUMMARY(宏观概述) /       │  │
│ │          STRUCTURE_OVERVIEW(结构概览) / UNKNOWN"                          │  │
│ │ 影响: 导航策略(深度优先 vs 广度优先)                                        │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 4b: 从 PG 加载 Section Tree ─────────────────────────────────────────────┐ │
│ │ 查 PG: `document_sections` 表                                             │  │
│ │ SELECT * FROM document_sections WHERE document_id=... ORDER BY sort_order │  │
│ │ → 构建当前文档的完整层级树                                                  │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 4c: 🟡 Collector Agent 导航循环 ─────────────────────────────────────────┐ │
│ │ 每轮导航 = 1 次 LLM 调用 + 1 次 PG 查询                                     │  │
│ │                                                                          │  │
│ │    ┌──────────────────────────────────────────┐                         │  │
│ │    │ ① 查 PG: load_child_sections(scope)      │                         │  │
│ │    │    SELECT FROM document_sections          │                         │  │
│ │    │    WHERE parent_section_id = ...          │                         │  │
│ │    │    → [{path, title, level, is_leaf, ...}] │                         │  │
│ │    └──────────────┬───────────────────────────┘                         │  │
│ │                   ▼                                                      │  │
│ │    ┌──────────────────────────────────────────┐                         │  │
│ │    │ ② 构建 Legal Actions                     │                         │  │
│ │    │   每个可见子节点 → [EXPAND] / [COLLECT]   │                         │  │
│ │    │   有父节点 → [BACK]                       │                         │  │
│ │    │   有图片/表格 → [SEARCH_*]                │                         │  │
│ │    │   始终可用 → [FINISH]                     │                         │  │
│ │    └──────────────┬───────────────────────────┘                         │  │
│ │                   ▼                                                      │  │
│ │    ┌──────────────────────────────────────────┐                         │  │
│ │    │ ③ 🟡 LLM 导航决策                         │                         │  │
│ │    │   prompt: COLLECTOR_PROMPT                │                         │  │
│ │    │   "当前位置:{scope}, 可见子节点:[...],       │                         │  │
│ │    │    历史:[...], 预算:65%, query:{query}"    │                         │  │
│ │    │   → {action:EXPAND, id:"B",               │                         │  │
│ │    │      collect:[{id:"A", conf:0.8}],        │                         │  │
│ │    │      reason:"..."}                       │                         │  │
│ │    └──────────────┬───────────────────────────┘                         │  │
│ │                   ▼                                                      │  │
│ │    ┌──────────────────────────────────────────┐                         │  │
│ │    │ ④ 执行动作                                │                         │  │
│ │    │   EXPAND → scope = drill_path             │                         │  │
│ │    │   COLLECT → collected_paths += [path]     │                         │  │
│ │    │   BACK → scope = parent                   │                         │  │
│ │    │   FINISH → break                          │                         │  │
│ │    │   SEARCH_* → 触发步骤 4d                   │                         │  │
│ │    └──────────────┬───────────────────────────┘                         │  │
│ │                   │                                                      │  │
│ │    ← 循环直到 FINISH / 预算耗尽 / 超时 / max_steps                         │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 4d: [条件触发] 🟡 LLM + VLM Asset 搜索 ─────────────────────────────────┐  │
│ │ 当 LLM 选择 SEARCH_IMAGES 或 SEARCH_TABLES 时触发:                          │  │
│ │                                                                          │  │
│ │ ① 查 PG: SELECT FROM document_chunks                                     │  │
│ │    WHERE document_id=... AND scope_path LIKE ...                          │  │
│ │    AND chunk_type='image'/'table'                                        │  │
│ │    → asset candidates (metadata 含摘要、标题、路径)                        │  │
│ │                                                                          │  │
│ │ ② 🟡 LLM 逐个判断 asset candidate 是否匹配 query                            │  │
│ │    输入: asset metadata + query + 上下文                                  │  │
│ │    输出: {"verdict": "matched", "reason": "该图展示了Transformer架构"}     │  │
│ │                                                                          │  │
│ │ ③ [仅 image] 🟡 VLM 看图判断                                               │  │
│ │    对 LLM 不确定的图片, VLM 看实际图片内容                                   │  │
│ │                                                                          │  │
│ │ ④ 结果注入下一轮导航 prompt (作为 search_context)                            │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 4e: 批量加载收集的内容 ──────────────────────────────────────────────────┐ │
│ │ 查 PG: `document_chunks`                                                  │  │
│ │ 对 collected_paths 中每个 path:                                            │  │
│ │   SELECT content, chunk_type, sort_order                                 │  │
│ │   FROM document_chunks dc                                                │  │
│ │   JOIN document_sections ds ON dc.section_id = ds.section_id             │  │
│ │   WHERE ds.section_path LIKE '{collected_path}%'                         │  │
│ │   ORDER BY dc.sort_order                                                 │  │
│ │ → 构建 DocTreeNode 树 (reparent + 子节点 outline)                          │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│ ┌─ 4f: 协调 Assets ────────────────────────────────────────────────────────┐ │
│ │ 将 SEARCH 收集的图片/表格插入 DocTreeNode 树中对应的 section                 │  │
│ │ reconcile_deferred_assets(root, doc_pending_assets)                       │  │
│ └──────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 5: Phase 3 — 证据文本渲染                                                │
│ 数据源: 内存 (Phase 2 已从 PG 加载)                                            │
│                                                                              │
│ 遍历 DocTreeNode 树:                                                          │
│   [文档: 机器学习导论.pdf]                                                     │
│     [第一章: 概述]                  ← 来自 document_sections 的层级信息         │
│       这是第一章的完整正文...        ← 来自 document_chunks 的 content          │
│     [第二章: 方法]                                                             │
│       [2.1: 监督学习]                                                          │
│         详细的监督学习内容...                                                   │
│       [2.2: 无监督学习]                                                        │
│         ...                                                                   │
│                                                                              │
│ trim_evidence_to_budget(evidence_text, context_remaining, ...)                │
│ → 超预算时从尾部开始裁剪                                                       │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 步骤 6: 结果组装 + 缓存写入                                                    │
│                                                                              │
│ ① 写入 Redis 缓存 (步骤 0 的 cache set)                                       │
│ ② 异步更新 retrieval_hit_stats (PG analytics)                                 │
│ ③ 组装最终 JSON:                                                             │
│    {                                                                         │
│      "namespace": "...",                                                     │
│      "query": "...",                                                         │
│      "router_used": "agentic_llm" | "workflow_decomposed",                   │
│      "evidence_text": "<层级化的证据文本>",                                     │
│      "answer_text": "",            ← Knowhere 不生成答案                     │
│      "referenced_chunks": [{chunk_id, document_id, section_path, ...}],      │
│      "results": [{chunk_id, content, score, source: {...}, citation, ...}],  │
│      "decision_trace": [{step_index, agent, phase, action, result, ...}]     │
│    }                                                                         │
└─────────────────────────────────────────────────────────────────────────────┘

```

