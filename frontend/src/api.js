async function parse(res) {
  let data
  try {
    data = await res.json()
  } catch {
    data = { ok: false, error: `HTTP ${res.status}` }
  }
  if (!res.ok || (data && data.ok === false)) {
    const err = new Error((data && data.error) || `HTTP ${res.status}`)
    err.payload = data
    throw err
  }
  return data
}

const jsonHeaders = { 'Content-Type': 'application/json' }

export const api = {
  get: (path) => fetch(path).then(parse),
  post: (path, body) => fetch(path, { method: 'POST', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  put: (path, body) => fetch(path, { method: 'PUT', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  patch: (path, body) => fetch(path, { method: 'PATCH', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  del: (path) => fetch(path, { method: 'DELETE' }).then(parse),
  upload: (path, blob) => fetch(path, { method: 'POST', body: blob }).then(parse)
}
