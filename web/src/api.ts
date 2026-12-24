export type SettingValue = number | string | boolean;
export type Settings = Record<string, SettingValue>;

type SettingBase = { id: string; label: string };
export type NumberSetting = SettingBase & {
  type: "number";
  default: number;
  min: number;
  max: number;
  step: number;
  share_of_splats?: number;
};
export type ChoiceSetting = SettingBase & {
  type: "choice";
  default: string;
  choices: { value: string; label: string }[];
};
export type SwitchSetting = SettingBase & { type: "switch"; default: boolean };
export type Setting = NumberSetting | ChoiceSetting | SwitchSetting;

export type InputCamera = {
  position: [number, number, number];
  target: [number, number, number];
};

export type Forecast = { usd: number; seconds: number };

export type JobInput = {
  name: string;
  bytes: number;
  splats: number | null;
  view_url: string | null;
  camera?: InputCamera;
};

export type JobResult = {
  name: string;
  bytes: number;
  splats: number;
  url: string;
  view_url: string;
};

export type Job = {
  id: string;
  model: string;
  state: "queued" | "running" | "done" | "failed";
  step: string | null;
  progress: number;
  error: string | null;
  settings: Settings;
  forecast: Forecast | null;
  usd: number | null;
  seconds: number | null;
  input: JobInput;
  result: JobResult | null;
  started_at: string;
  deleted_at: string | null;
};

export type Sample = {
  id: string;
  name: string;
  credit: string;
  credit_url: string;
  camera?: InputCamera;
  job?: Job | null;
};

export type Model = {
  id: string;
  name: string;
  summary: string;
  state: "planned" | "training" | "ready";
  baseline?: { name: string; url: string; text: string };
  input?: { types: string[]; max_bytes: number; max_splats: number };
  settings?: Setting[];
  samples?: Sample[];
  numbers?: { label: string; value: string }[];
  job?: unknown;
};

export type Status = {
  signed_in: boolean;
  month_usd: number;
  today_usd: number;
  day_limit_usd: number;
  opens_at: string | null;
};

export type JobRequest = {
  model: string;
  settings: Settings;
} & ({ file: string } | { sample: string });

export class ApiError extends Error {
  constructor(
    sentence: string,
    readonly status: number,
    readonly opensAt?: string,
  ) {
    super(sentence);
  }
}

async function send<Answer>(path: string, init?: RequestInit): Promise<Answer> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new ApiError(
      "The server does not answer. Check your connection and try again.",
      0,
    );
  }

  const answer = await response.json().catch(() => null);
  if (!response.ok || answer === null) {
    throw new ApiError(
      answer?.error ?? "The server had a problem. Try again in a minute.",
      response.status,
      answer?.opens_at,
    );
  }
  return answer;
}

function post<Answer>(path: string, body: unknown = {}, signal?: AbortSignal) {
  return send<Answer>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export const getModels = () => send<Model[]>("/api/models");
export const getStatus = () => send<Status>("/api/status");
export const getJob = (id: string, signal?: AbortSignal) =>
  send<Job>(`/api/jobs/${encodeURIComponent(id)}`, { signal });
export const getJobs = (model: string, signal?: AbortSignal) =>
  send<Job[]>(`/api/jobs?model=${encodeURIComponent(model)}`, { signal });
export const getForecast = (request: JobRequest, signal: AbortSignal) =>
  post<Forecast>("/api/forecast", request, signal);
export const startJob = (request: JobRequest) =>
  post<Job>("/api/jobs", request);
export const signIn = (token: string) => post("/api/sign-in", { token });
export const signOut = () => post("/api/sign-out");
export const getDeviceLink = () =>
  post<{ url: string; expires_at: string }>("/api/device-links");

export async function uploadFile(
  file: File,
  onProgress: (fraction: number) => void,
  signal: AbortSignal,
): Promise<{ id: string; splats: number | null }> {
  const { id, received: alreadyReceived } = await post<{
    id: string;
    received: number;
  }>("/api/files", { name: file.name, bytes: file.size }, signal);

  let received = alreadyReceived;
  let splats: number | null = null;
  let failedTries = 0;
  while (received < file.size) {
    try {
      const answer = await send<{ received: number; splats?: number }>(
        `/api/files/${encodeURIComponent(id)}?offset=${received}`,
        {
          method: "PUT",
          body: file.slice(received, received + 8 * 1024 * 1024),
          signal,
        },
      );
      received = answer.received;
      splats = answer.splats ?? null;
      failedTries = 0;
      onProgress(received / file.size);
    } catch (error) {
      const isConnectionLost = error instanceof ApiError && error.status === 0;
      failedTries += 1;
      if (!isConnectionLost || failedTries === 3) throw error;
    }
  }
  return { id, splats };
}
