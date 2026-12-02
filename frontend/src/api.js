const API = "http://127.0.0.1:5001/api";

async function parse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

export const getModules = () => fetch(`${API}/modules`).then(parse);

export const getHistory = (limit = 20) =>
  fetch(`${API}/history?limit=${limit}`).then(parse);

export function predict(module, file, explain) {
  const body = new FormData();
  body.append("module", module);
  body.append("image", file);
  body.append("explain", explain ? "true" : "false");
  return fetch(`${API}/predict`, { method: "POST", body }).then(parse);
}