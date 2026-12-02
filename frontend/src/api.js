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

// fetch 无超时会让 loading 状态永久卡死；普通请求 15s、上传 120s（大视频本地也够）
function fetchWithTimeout(url, opts = {}, ms = 15000) {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), ms)
  return fetch(url, { ...opts, signal: ctl.signal }).finally(() => clearTimeout(timer))
}

export const api = {
  get: (path) => fetchWithTimeout(path).then(parse),
  post: (path, body) => fetchWithTimeout(path, { method: 'POST', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  put: (path, body) => fetchWithTimeout(path, { method: 'PUT', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  patch: (path, body) => fetchWithTimeout(path, { method: 'PATCH', headers: jsonHeaders, body: JSON.stringify(body || {}) }).then(parse),
  del: (path) => fetchWithTimeout(path, { method: 'DELETE' }).then(parse),
  upload: (path, blob) => fetchWithTimeout(path, { method: 'POST', body: blob }, 120000).then(parse)
}
