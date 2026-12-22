import type {
  AnatomyAnnotation3D,
  ExplainResponse,
  GroundTruthResponse,
  HealthResponse,
  LLMProvider,
  PredictResponse,
  SamplesResponse,
} from "./types";

const API_BASE = "";

export function toPngDataUrl(b64: string): string {
  return b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
}

async function extractErrorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: string };
    if (body && typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    return `Erreur serveur HTTP ${res.status}.`;
  }
  return `Erreur serveur HTTP ${res.status}.`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`, { signal });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as HealthResponse;
}

export async function fetchSamples(
  signal?: AbortSignal,
  includeTruth = false
): Promise<SamplesResponse> {
  const query = includeTruth ? "?include_truth=true" : "";
  const res = await fetch(`${API_BASE}/api/samples${query}`, { signal });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as SamplesResponse;
}

export async function fetchGroundTruth(
  sampleId: string,
  signal?: AbortSignal
): Promise<GroundTruthResponse> {
  const res = await fetch(
    `${API_BASE}/api/samples/${encodeURIComponent(sampleId)}/ground-truth`,
    { signal }
  );
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as GroundTruthResponse;
}

export async function predictUpload(params: {
  file: File;
  llmProvider: LLMProvider;
  signal?: AbortSignal;
}): Promise<PredictResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("llm_provider", params.llmProvider);
  form.append("blind_mode", "false");

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: form,
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as PredictResponse;
}

export async function predictSample(params: {
  sampleId: string;
  llmProvider: LLMProvider;
  blindMode: boolean;
  signal?: AbortSignal;
}): Promise<PredictResponse> {
  const form = new FormData();
  form.append("sample_id", params.sampleId);
  form.append("llm_provider", params.llmProvider);
  form.append("blind_mode", params.blindMode ? "true" : "false");

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: form,
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as PredictResponse;
}

export async function remap3D(params: {
  cacheKey: string;
  llmProvider: LLMProvider;
  signal?: AbortSignal;
}): Promise<AnatomyAnnotation3D> {
  const res = await fetch(`${API_BASE}/api/remap-3d`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      cache_key: params.cacheKey,
      llm_provider: params.llmProvider,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as AnatomyAnnotation3D;
}

export async function fetchExplain(params: {
  cacheKey: string;
  targetClass: number | null;
  signal?: AbortSignal;
}): Promise<ExplainResponse> {
  const res = await fetch(`${API_BASE}/api/explain`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      cache_key: params.cacheKey,
      target_class: params.targetClass,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as ExplainResponse;
}
