import type { DatabaseSync } from "node:sqlite";
import { truncateUtf16Safe } from "../utils.js";
import { cosineSimilarity, parseEmbedding } from "./internal.js";

const vectorToBlob = (embedding: number[]): Buffer =>
  Buffer.from(new Float32Array(embedding).buffer);

export type SearchSource = string;

export type SearchRowResult = {
  id: string;
  path: string;
  startLine: number;
  endLine: number;
  score: number;
  snippet: string;
  source: SearchSource;
};

export async function searchVector(params: {
  db: DatabaseSync;
  vectorTable: string;
  providerModel: string;
  queryVec: number[];
  limit: number;
  snippetMaxChars: number;
  ensureVectorReady: (dimensions: number) => Promise<boolean>;
  sourceFilterVec: { sql: string; params: SearchSource[] };
  sourceFilterChunks: { sql: string; params: SearchSource[] };
}): Promise<SearchRowResult[]> {
  if (params.queryVec.length === 0 || params.limit <= 0) {
    return [];
  }
  if (await params.ensureVectorReady(params.queryVec.length)) {
    /*
      - vec_distance_cosine(v.embedding, ?) — sqlite-vec 扩展的函数，计算存储的 embedding 和查询向量之间的余弦距离（0=完全相同，越大越不相似）
      - FROM vectorTable v JOIN chunks c ON c.id = v.id — 向量表只存 id + embedding，元数据（path、行号、文本）在 chunks 表里，通过 id 关联
      - WHERE c.model = ? — 只匹配当前 embedding 模型生成的 chunk（换模型后旧向量不可比）
      - ORDER BY dist ASC LIMIT ? — 距离升序，取余弦距离最近的 N 条
      就是"拿查询向量去向量表里找最相似的 chunk，顺带从 chunks 表捞出元数据"。
    */

    const rows = params.db
      .prepare(
        `SELECT c.id, c.path, c.start_line, c.end_line, c.text,\n` +
          `       c.source,\n` +
          `       vec_distance_cosine(v.embedding, ?) AS dist\n` +
          `  FROM ${params.vectorTable} v\n` +
          `  JOIN chunks c ON c.id = v.id\n` +
          ` WHERE c.model = ?${params.sourceFilterVec.sql}\n` +
          ` ORDER BY dist ASC\n` +
          ` LIMIT ?`,
      )
      .all(
        vectorToBlob(params.queryVec), // 查询向量转成二进制
        params.providerModel,
        ...params.sourceFilterVec.params,
        params.limit,
      ) as Array<{
      id: string;
      path: string;
      start_line: number;
      end_line: number;
      text: string;
      source: SearchSource;
      dist: number;
    }>;
    return rows.map((row) => ({
      id: row.id,
      path: row.path,
      startLine: row.start_line,
      endLine: row.end_line,
      // vec_distance_cosine 返回的是距离（0~1，越小越相似），但后续合并需要的是相似度分数（0~1，越大越相似）。1 - dist 就完成了这个转换。
      score: 1 - row.dist,
      // 把 chunk 文本截断到最大字符数限制，返回给调用方作为搜索结果的摘要片段（snippet）。
      // 用 truncateUtf16Safe 而不是简单的 .slice() 是为了避免在 UTF-16 代理对（emoji、部分中文等多字节字符）中间截断，防止产生乱码。
      snippet: truncateUtf16Safe(row.text, params.snippetMaxChars),
      source: row.source,
    }));
  }

  const candidates = listChunks({
    db: params.db,
    providerModel: params.providerModel,
    sourceFilter: params.sourceFilterChunks,
  });
  const scored = candidates
    .map((chunk) => ({
      chunk,
      score: cosineSimilarity(params.queryVec, chunk.embedding),
    }))
    .filter((entry) => Number.isFinite(entry.score));
  return scored
    .toSorted((a, b) => b.score - a.score)
    .slice(0, params.limit)
    .map((entry) => ({
      id: entry.chunk.id,
      path: entry.chunk.path,
      startLine: entry.chunk.startLine,
      endLine: entry.chunk.endLine,
      score: entry.score,
      snippet: truncateUtf16Safe(entry.chunk.text, params.snippetMaxChars),
      source: entry.chunk.source,
    }));
}

export function listChunks(params: {
  db: DatabaseSync;
  providerModel: string;
  sourceFilter: { sql: string; params: SearchSource[] };
}): Array<{
  id: string;
  path: string;
  startLine: number;
  endLine: number;
  text: string;
  embedding: number[];
  source: SearchSource;
}> {
  const rows = params.db
    .prepare(
      `SELECT id, path, start_line, end_line, text, embedding, source\n` +
        `  FROM chunks\n` +
        ` WHERE model = ?${params.sourceFilter.sql}`,
    )
    .all(params.providerModel, ...params.sourceFilter.params) as Array<{
    id: string;
    path: string;
    start_line: number;
    end_line: number;
    text: string;
    embedding: string;
    source: SearchSource;
  }>;

  return rows.map((row) => ({
    id: row.id,
    path: row.path,
    startLine: row.start_line,
    endLine: row.end_line,
    text: row.text,
    embedding: parseEmbedding(row.embedding),
    source: row.source,
  }));
}

export async function searchKeyword(params: {
  db: DatabaseSync;
  ftsTable: string;
  providerModel: string | undefined;
  query: string;
  limit: number;
  snippetMaxChars: number;
  sourceFilter: { sql: string; params: SearchSource[] };
  buildFtsQuery: (raw: string) => string | null;
  bm25RankToScore: (rank: number) => number;
}): Promise<Array<SearchRowResult & { textScore: number }>> {
  if (params.limit <= 0) {
    return [];
  }
  const ftsQuery = params.buildFtsQuery(params.query);
  if (!ftsQuery) {
    return [];
  }

  // When providerModel is undefined (FTS-only mode), search all models
  const modelClause = params.providerModel ? " AND model = ?" : "";
  const modelParams = params.providerModel ? [params.providerModel] : [];

  /*
    bm25()参考: https://sqlite.org/fts5.html#the_bm25_function

    bm25() 返回值越小（越负）= 匹配越好
    内部公式基于经典 BM25，常量 k1=1.2、b=0.75 是硬编码的，不可调

    👇 下面的查询语句是 SQLite FTS5 的全文搜索查询。逐行看：
      - SELECT ... bm25(fts_table) AS rank — 从 FTS5 虚表中查出 chunk 的元数据（路径path、行号start_line/end_line、文本text），并计算每条结果的 BM25 相关性分数
      - WHERE fts_table MATCH ? — FTS5 的全文匹配语法，? 是用户的搜索词
      - modelClause / sourceFilter — 额外过滤条件（只查当前 embedding model 对应的 chunk、只查指定 source 类型）
      - ORDER BY rank ASC — FTS5 的 bm25() 返回值是负数，越小（越负）= 越相关，所以升序排列
      - LIMIT ? — 取前 N 条候选
  */

  const rows = params.db
    .prepare(
      `SELECT id, path, source, start_line, end_line, text,\n` +
        `       bm25(${params.ftsTable}) AS rank\n` +
        `  FROM ${params.ftsTable}\n` +
        ` WHERE ${params.ftsTable} MATCH ?${modelClause}${params.sourceFilter.sql}\n` +
        ` ORDER BY rank ASC\n` +
        ` LIMIT ?`,
    )
    .all(ftsQuery, ...modelParams, ...params.sourceFilter.params, params.limit) as Array<{
    id: string;
    path: string;
    source: SearchSource;
    start_line: number;
    end_line: number;
    text: string;
    rank: number;
  }>;

  /*
    bm25RankToScore 把 FTS5 的 BM25 rank 值转换成 0~1 的分数，这样才能和向量搜索的 cosine similarity（也是 0~1）放在一起做加权合并。

    // rank=0 (最相关) → 1/(1+0) = 1.0
    // rank=1          → 1/(1+1) = 0.5
    // rank=10         → 1/(1+10) ≈ 0.09

    因为 FTS5 的 bm25() 返回的是负数（越小越好），SQL 里已经按升序排了，到代码里 Math.max(0, rank) 把负值钳到 0。然后用 1/(1+rank) 映射成"越大越好"的 0~1 分数。
    这是 mergeHybridResults 能工作的前提 — 两路信号必须在同一个尺度上才能 vectorWeight * vectorScore + textWeight * textScore。
  */

  return rows.map((row) => {
    const textScore = params.bm25RankToScore(row.rank);
    return {
      id: row.id,
      path: row.path,
      startLine: row.start_line,
      endLine: row.end_line,
      score: textScore,
      textScore,
      snippet: truncateUtf16Safe(row.text, params.snippetMaxChars),
      source: row.source,
    };
  });
}
