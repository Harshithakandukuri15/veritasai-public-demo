import { PUBLIC_DEMO, demoApi } from "./demo";

export type Data = Record<string, any>;

export async function api<T = Data>(
  endpoint: string,
  payload?: Data
): Promise<T> {
  if (PUBLIC_DEMO) {
    return await demoApi(endpoint, payload) as T;
  }

  const controller = new AbortController();
  const timeout = window.setTimeout(
    () => controller.abort(),
    120000
  );

  try {
    const response = await fetch(
      `/api/v1/${endpoint}`,
      {
        method: payload === undefined ? "GET" : "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: payload === undefined
          ? undefined
          : JSON.stringify(payload),
        signal: controller.signal
      }
    );

    if (!response.ok) {
      const error = await response.json().catch(
        () => ({ detail: "Request failed" })
      );

      throw new Error(
        typeof error.detail === "string"
          ? error.detail
          : `Request failed (${response.status})`
      );
    }

    return await response.json() as T;
  } finally {
    window.clearTimeout(timeout);
  }
}

export function downloadJson(
  filename: string,
  data: unknown
) {
  const blob = new Blob(
    [JSON.stringify(data, null, 2)],
    { type: "application/json" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = filename;
  link.click();

  window.setTimeout(
    () => URL.revokeObjectURL(url),
    1000
  );
}
