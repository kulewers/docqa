export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** Calls the API on our own address. The browser adds the login cookie by itself. */
export async function send(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError(0, "The server cannot be reached. Please check your connection.");
  }
  if (!response.ok) throw new ApiError(response.status, await describe(response));
  return response;
}

export async function getJson<T>(path: string): Promise<T> {
  return (await (await send(path)).json()) as T;
}

export function jsonBody(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

/** Our own errors are `{detail: "..."}`, validation errors are a list, and a proxy sends HTML. */
async function describe(response: Response): Promise<string> {
  const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
  const detail = body?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((item: { msg?: string }) => item.msg).filter(Boolean);
    if (messages.length > 0) return messages.join(". ");
  }
  if (response.status === 429) return "Too many attempts. Please wait a minute and try again.";
  if (response.status === 413) return "The file is too large";
  return "Something went wrong. Please try again.";
}
