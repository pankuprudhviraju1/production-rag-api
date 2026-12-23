export type Mode = "vector" | "hybrid" | "rerank";
export const modes = {
  rerank: "Hybrid + rerank",
  hybrid: "Hybrid",
  vector: "Vector",
} as const;
export type Doc = {
  id: string;
  filename: string;
  pages: number;
  chunks: number;
  bundle?: object;
  ocr_pages?: number[];
  // Tab-only handle for verifying a citation. Never included in API requests.
  original?: File;
};
export type Config = {
  sample_id: string;
  model: string | null;
  key_required: boolean;
  demo?: boolean;
};
export type Passage = {
  id: number;
  document_id: string;
  filename: string;
  page: number;
  text: string;
  score: number | null;
  bm25: number | null;
  rrf: number | null;
  rerank: number | null;
  quote?: string;
};
export type Result = {
  answer: string;
  citations: Passage[];
  abstained: boolean;
  passages: Passage[];
  trace: {
    id: string;
    mode: Mode | "field";
    cached: boolean;
    fallback: boolean;
    latency_ms: number;
    engine: string;
    prompt: string | null;
    input_tokens: number | null;
    output_tokens: number | null;
    cost_usd: number | null;
    retrieval_ms: number;
    answer_ms: number;
  };
};
export type MetricsData = {
  questions: number;
  errors: number;
  p95_ms: number | null;
  cache_rate: number | null;
  cost_per_query: number | null;
  abstentions: number;
  positive: number;
  negative: number;
  fallbacks: number;
  evaluation: {
    queries: number;
    passages: number;
    modes: Record<
      Mode,
      { recall_at_5: number; mrr_at_5: number; p95_ms: number }
    >;
    qa: { passed: number; total: number };
  } | null;
};

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

let key = "";
export function setKey(value: string) {
  key = value;
}

async function request(path: string, method: string, body?: object) {
  const headers = new Headers();
  if (key) headers.set("X-API-Key", key);
  const upload = body instanceof FormData;
  if (body && !upload) headers.set("Content-Type", "application/json");
  const response = await fetch("/api/" + path, {
    method,
    headers,
    body: upload ? body : JSON.stringify(body),
    signal: AbortSignal.timeout(75000),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiError(
      typeof data.detail === "string"
        ? data.detail
        : "Request failed. Please try again.",
      response.status,
    );
  }
  return response;
}

export async function api<T>(
  path: string,
  method = "GET",
  body?: object,
): Promise<T> {
  const r = await request(path, method, body);
  return r.status === 204 ? (undefined as T) : await r.json();
}

export async function ask(
  body: object,
  update: (value: string) => void,
): Promise<Result> {
  const response = await request("ask/stream", "POST", body);
  const reader = response
    .body!.pipeThrough(new TextDecoderStream())
    .getReader();
  let buffer = "",
    answer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) throw new Error("Answer interrupted. Please retry.");
      buffer += value;
      const packets = buffer.split("\n\n");
      buffer = packets.pop()!;
      for (const packet of packets) {
        const [event, data] = packet.split("\n");
        const payload = JSON.parse(data.slice(6));
        if (event === "event: error")
          throw new ApiError(payload.detail, payload.status);
        if (event === "event: delta") {
          answer += payload;
          update(answer);
        }
        if (event === "event: done") return payload;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
