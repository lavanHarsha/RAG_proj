export async function api(path, { method = "GET", data, csrf } = {}) {
  const headers = {};
  if (data) headers["Content-Type"] = "application/json";
  if (csrf) headers["X-CSRF-Token"] = csrf;
  const response = await fetch(`/api${path}`, {
    method,
    headers,
    body: data ? JSON.stringify(data) : undefined,
  });
  if (response.status === 204) return;
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error?.message || "The request failed.");
    error.status = response.status;
    throw error;
  }
  return result;
}

export function sendFiles(collection, files, csrf, onProgress) {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/collections/${collection}/documents`);
    request.responseType = "json";
    request.setRequestHeader("X-CSRF-Token", csrf);
    request.upload.onprogress = ({ lengthComputable, loaded, total }) => {
      if (lengthComputable) onProgress(Math.floor((loaded / total) * 100));
    };
    request.onload = () => {
      if (request.status === 202 && request.response) resolve(request.response);
      else reject(new Error(request.response?.error?.message || "Upload failed."));
    };
    request.onerror = () => reject(new Error("The connection was interrupted during upload."));
    request.send(form);
  });
}
