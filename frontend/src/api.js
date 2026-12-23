export async function api(path, { method = "GET", data, csrf, signal } = {}) {
  const headers = {};
  if (data) headers["Content-Type"] = "application/json";
  if (csrf) headers["X-CSRF-Token"] = csrf;
  const response = await fetch(`/api${path}`, {
    method,
    headers,
    body: data ? JSON.stringify(data) : undefined,
    signal,
  });
  if (response.status === 204) return;
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(result?.error?.message || `The request failed (HTTP ${response.status}).`);
    error.status = response.status;
    throw error;
  }
  if (result === null) throw new Error("The workspace returned an unreadable response.");
  return result;
}

export function sendFiles(collection, files, csrf, onProgress, signal) {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/collections/${collection}/documents`);
    request.responseType = "json";
    request.setRequestHeader("X-CSRF-Token", csrf);
    const abort = () => request.abort();
    signal?.addEventListener("abort", abort, { once: true });
    request.onloadend = () => signal?.removeEventListener("abort", abort);
    request.onabort = () => reject(new DOMException("Upload cancelled.", "AbortError"));
    request.upload.onprogress = ({ lengthComputable, loaded, total }) => {
      if (lengthComputable) onProgress(Math.floor((loaded / total) * 100));
    };
    request.onload = () => {
      if (request.status === 202 && request.response) resolve(request.response);
      else {
        const error = new Error(request.response?.error?.message || "Upload failed.");
        error.status = request.status;
        reject(error);
      }
    };
    request.onerror = () => reject(new Error("The connection was interrupted during upload."));
    request.send(form);
  });
}
