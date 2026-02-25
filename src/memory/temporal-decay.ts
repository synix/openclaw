import fs from "node:fs/promises";
import path from "node:path";

export type TemporalDecayConfig = {
  enabled: boolean;
  halfLifeDays: number;
};

export const DEFAULT_TEMPORAL_DECAY_CONFIG: TemporalDecayConfig = {
  enabled: false,
  halfLifeDays: 30,
};

const DAY_MS = 24 * 60 * 60 * 1000;
const DATED_MEMORY_PATH_RE = /(?:^|\/)memory\/(\d{4})-(\d{2})-(\d{2})\.md$/;

export function toDecayLambda(halfLifeDays: number): number {
  if (!Number.isFinite(halfLifeDays) || halfLifeDays <= 0) {
    return 0;
  }
  return Math.LN2 / halfLifeDays;
}

export function calculateTemporalDecayMultiplier(params: {
  ageInDays: number;
  halfLifeDays: number;
}): number {
  // 把半衰期转成衰减系数 λ = ln(2) / halfLifeDays。
  // 半衰期 30 天 → λ ≈ 0.0231。
  const lambda = toDecayLambda(params.halfLifeDays);
  // 年龄不能为负数（未来的日期钳到 0，等于不衰减）。
  const clampedAge = Math.max(0, params.ageInDays);
  // 防御：λ 无效（半衰期无穷大或非法值）或年龄是 NaN/Infinity 时，返回 1（不衰减）。
  if (lambda <= 0 || !Number.isFinite(clampedAge)) {
    return 1;
  }
  /*
    核心公式：e^(-λ × age)。这就是指数衰减：
    - age=0 → e^0 = 1.0（今天，不打折）
    - age=30 → e^(-0.0231×30) = e^(-ln2) = 0.5（半衰期，打五折）
    - age=60 → 0.25
    - age=90 → 0.125

    返回值是 0~1 的乘数，乘到搜索分数(score)上就完成了时间衰减。
  */
  return Math.exp(-lambda * clampedAge);
}

export function applyTemporalDecayToScore(params: {
  score: number;
  ageInDays: number;
  halfLifeDays: number;
}): number {
  return params.score * calculateTemporalDecayMultiplier(params);
}

/*
  从文件路径里提取日期。比如 memory/2026-02-24.md → 解析出 2026-02-24 这个 Date 对象。

  这是给时间衰减用的 — 日期型 memory 文件（memory/YYYY-MM-DD.md）的"年龄"直接从文件名算，而不是用 mtime。
  匹配不上日期格式的路径（比如 MEMORY.md、memory/network.md）返回 null，这些文件被视为"常青"文件，不做衰减。
*/

function parseMemoryDateFromPath(filePath: string): Date | null {
  const normalized = filePath.replaceAll("\\", "/").replace(/^\.\//, "");
  const match = DATED_MEMORY_PATH_RE.exec(normalized);
  if (!match) {
    return null;
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (!Number.isInteger(year) || !Number.isInteger(month) || !Number.isInteger(day)) {
    return null;
  }

  const timestamp = Date.UTC(year, month - 1, day);
  const parsed = new Date(timestamp);
  if (
    parsed.getUTCFullYear() !== year ||
    parsed.getUTCMonth() !== month - 1 ||
    parsed.getUTCDate() !== day
  ) {
    return null;
  }

  return parsed;
}

/*
  判断一个 memory 文件是不是"常青"文件（永远不做时间衰减）。规则:
    - MEMORY.md → 常青
    - memory/ 下不含日期的文件（如 memory/network.md、memory/projects.md）→ 常青
    - memory/2026-02-24.md 这种带日期的 → 不是常青，会被时间衰减

  就是和 parseMemoryDateFromPath 配合的:
    能解析出日期的做衰减，解析不出的且在 memory 路径下的视为长期参考资料，分数永远不打折。
*/

function isEvergreenMemoryPath(filePath: string): boolean {
  const normalized = filePath.replaceAll("\\", "/").replace(/^\.\//, "");
  if (normalized === "MEMORY.md" || normalized === "memory.md") {
    return true;
  }
  if (!normalized.startsWith("memory/")) {
    return false;
  }
  return !DATED_MEMORY_PATH_RE.test(normalized);
}

async function extractTimestamp(params: {
  filePath: string;
  source?: string;
  workspaceDir?: string;
}): Promise<Date | null> {
  const fromPath = parseMemoryDateFromPath(params.filePath);
  if (fromPath) {
    return fromPath;
  }

  // Memory root/topic files are evergreen knowledge and should not decay.
  if (params.source === "memory" && isEvergreenMemoryPath(params.filePath)) {
    return null;
  }

  /*
    没有 workspaceDir 就无法把相对路径拼成绝对路径去读文件的 mtime。

    这是走到这一步的情况：文件名里没日期，也不是常青文件（比如 session 来源的 chunk），需要用文件修改时间作为时间戳。
    但要 fs.stat(absolutePath) 就得知道文件的完整路径，workspaceDir 是拼路径的基础。没有它就没法获取 mtime，只能返回 null（不做衰减）。
  */

  if (!params.workspaceDir) {
    return null;
  }

  const absolutePath = path.isAbsolute(params.filePath)
    ? params.filePath
    : path.resolve(params.workspaceDir, params.filePath);

  // 这是 extractTimestamp 的最后兜底：文件名没日期、又不是常青文件时，用 mtime 作为"这条记忆有多旧"的依据。
  try {
    const stat = await fs.stat(absolutePath);
    if (!Number.isFinite(stat.mtimeMs)) {
      return null;
    }
    return new Date(stat.mtimeMs);
  } catch {
    return null;
  }
}

// 用当前时间减去时间戳，算出"这条记忆距今多少天"。
// 结果是浮点数（比如 0.5 天、7.3 天），传给衰减公式 e^(-λ × ageInDays) 用。
function ageInDaysFromTimestamp(timestamp: Date, nowMs: number): number {
  const ageMs = Math.max(0, nowMs - timestamp.getTime());
  return ageMs / DAY_MS;
}

export async function applyTemporalDecayToHybridResults<
  T extends { path: string; score: number; source: string },
>(params: {
  results: T[];
  temporalDecay?: Partial<TemporalDecayConfig>;
  workspaceDir?: string;
  nowMs?: number;
}): Promise<T[]> {
  const config = { ...DEFAULT_TEMPORAL_DECAY_CONFIG, ...params.temporalDecay };
  if (!config.enabled) {
    return [...params.results];
  }

  const nowMs = params.nowMs ?? Date.now();
  const timestampPromiseCache = new Map<string, Promise<Date | null>>();

  return Promise.all(
    params.results.map(async (entry) => {
      const cacheKey = `${entry.source}:${entry.path}`;
      let timestampPromise = timestampPromiseCache.get(cacheKey);
      if (!timestampPromise) {
        timestampPromise = extractTimestamp({
          filePath: entry.path,
          source: entry.source,
          workspaceDir: params.workspaceDir,
        });
        timestampPromiseCache.set(cacheKey, timestampPromise);
      }

      // 如果拿不到时间戳（extractTimestamp 返回 null），就原样返回这条结果，不做任何衰减。
      // 也就是说：常青文件、没有 workspaceDir、文件不存在、mtime 异常——这些情况下分数都保持不变，等于豁免了时间衰减。
      const timestamp = await timestampPromise;
      if (!timestamp) {
        return entry;
      }

      const decayedScore = applyTemporalDecayToScore({
        score: entry.score,
        ageInDays: ageInDaysFromTimestamp(timestamp, nowMs),
        // 默认 30 天, 也就是一条记忆每过 30 天分数减半。
        halfLifeDays: config.halfLifeDays,
      });

      return {
        ...entry,
        score: decayedScore,
      };
    }),
  );
}
