// 标注训练：环境检测 + 启动 Python 训练 worker + 流式日志/进度/取消。
// 只在普通主窗口使用；训练依赖隔离在 Python 子进程，C++ 后端不引入 torch。
const fs = require('node:fs')
const path = require('node:path')
const { spawn, execFile } = require('node:child_process')

const PROJECT_ROOT = path.resolve(__dirname, '..', '..')
const WORKER = path.join(PROJECT_ROOT, 'tools', 'yolo_train_worker.py')
const DATASETS_DIR = path.join(PROJECT_ROOT, 'data', 'datasets')
const MODELS_DIR = path.join(PROJECT_ROOT, 'data', 'models', 'yolo')

let active = null
let cancelled = false
let lastDone = null

function pythonCmd() {
  return process.env.VN_PYTHON || 'python'
}

function pyEnv(extra) {
  const env = { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1', ...(extra || {}) }
  // 清理代理变量：代理不稳时 ultralytics 下载基础权重要求直连（与 setup-tools 一致）
  for (const k of ['HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy']) delete env[k]
  return env
}

function checkEnv() {
  const code = [
    'import json, sys',
    'out = {"python": sys.version.split()[0]}',
    'try:',
    '    import ultralytics; out["ultralytics"] = ultralytics.__version__',
    'except Exception as e:',
    '    out["ultralytics"] = ""; out["error"] = str(e)',
    'try:',
    '    import torch; out["torch"] = torch.__version__; out["cuda"] = bool(torch.cuda.is_available())',
    'except Exception:',
    '    out["torch"] = ""; out["cuda"] = False',
    'print(json.dumps(out))'
  ].join('\n')
  return new Promise((resolve) => {
    execFile(pythonCmd(), ['-c', code], {
      cwd: PROJECT_ROOT,
      env: pyEnv(),
      timeout: 25000,
      windowsHide: true,
      maxBuffer: 1024 * 1024
    }, (err, stdout) => {
      if (err) {
        return resolve({ ok: false, python: '', error: '未找到可用的 Python：' + String(err.message || err).slice(0, 160) })
      }
      try {
        const lines = String(stdout).trim().split(/\r?\n/)
        const j = JSON.parse(lines[lines.length - 1])
        resolve({
          ok: !!j.ultralytics,
          python: j.python || '',
          ultralytics: j.ultralytics || '',
          torch: j.torch || '',
          cuda: !!j.cuda,
          error: j.ultralytics ? '' : ('未安装 ultralytics：' + (j.error || 'pip install ultralytics'))
        })
      } catch (e) {
        resolve({ ok: false, python: '', error: '无法解析 Python 环境检测结果' })
      }
    })
  })
}

function readDatasetTask(datasetDir) {
  try {
    const meta = JSON.parse(fs.readFileSync(path.join(datasetDir, 'meta.json'), 'utf8'))
    const t = String(meta.task || 'detect')
    return ['detect', 'classify', 'segment', 'pose', 'obb'].includes(t) ? t : 'detect'
  } catch (e) {
    return 'detect'
  }
}

function baseForTask(task) {
  if (task === 'classify') return 'yolo11n-cls.pt'
  if (task === 'segment') return 'yolo11n-seg.pt'
  if (task === 'pose') return 'yolo11n-pose.pt'
  if (task === 'obb') return 'yolo11n-obb.pt'
  return 'yolo11n.pt'
}

function start(opts, onEvent) {
  if (active) return { ok: false, error: '已有训练任务在运行' }
  const datasetId = String((opts && opts.datasetId) || '')
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(datasetId)) return { ok: false, error: '数据集 id 非法' }
  const datasetDir = path.join(DATASETS_DIR, datasetId)
  if (!fs.existsSync(path.join(datasetDir, 'meta.json'))) return { ok: false, error: '数据集不存在' }
  const task = readDatasetTask(datasetDir)

  const name = String((opts && opts.name) || '').trim() || ('model_' + Date.now())
  const epochs = Math.max(1, Math.min(300, Number((opts && opts.epochs) || 30)))
  const defaultImg = task === 'classify' ? 224 : 448
  const imgsz = Math.max(160, Math.min(1280, Number((opts && opts.imgsz) || defaultImg)))
  const batch = Math.max(1, Math.min(128, Number((opts && opts.batch) || 16)))
  const deviceRaw = String((opts && opts.device) || 'auto')
  const device = ['cpu', 'auto', '0'].includes(deviceRaw) ? deviceRaw : 'auto'
  // 基础权重必须与任务匹配：分类/分割/检测各用对应的预训练权重
  const want = baseForTask(task)
  const baseGiven = String((opts && opts.base) || '')
  const baseOk = task === 'classify' ? baseGiven.includes('-cls')
    : task === 'segment' ? baseGiven.includes('-seg')
    : task === 'pose' ? baseGiven.includes('-pose')
    : task === 'obb' ? baseGiven.includes('-obb')
    : (baseGiven && !/-cls|-seg|-pose|-obb/.test(baseGiven))
  const base = baseOk ? baseGiven : want
  const id = 'm' + Date.now().toString(36)

  const args = [
    WORKER,
    '--dataset', datasetDir,
    '--name', name,
    '--id', id,
    '--task', task,
    '--epochs', String(epochs),
    '--imgsz', String(imgsz),
    '--batch', String(batch),
    '--device', device,
    '--base', base
  ]

  cancelled = false
  lastDone = null
  const child = spawn(pythonCmd(), args, {
    cwd: PROJECT_ROOT,
    env: pyEnv(),
    windowsHide: true
  })
  active = child

  let outBuf = ''
  let errBuf = ''
  let doneEvent = null

  const emit = (ev) => { try { onEvent && onEvent(ev) } catch (e) { /* ignore */ } }

  const ANSI_RE = /\x1b\[[0-9;?]*[ -/]*[@-~]/g
  const handleLine = (line, stream) => {
    const rawText = line.replace(/\r$/, '')
    const text = rawText.replace(ANSI_RE, '')
    if (!text.trim()) return
    if (stream === 'stdout' && text.startsWith('@@')) {
      try {
        const ev = JSON.parse(text.slice(2))
        if (ev && ev.type === 'done') { doneEvent = ev; lastDone = ev }
        emit(ev)
        return
      } catch (e) { /* 非 JSON 行按普通日志 */ }
    }
    emit({ type: 'log', text, stream })
  }

  const consume = (chunk, stream) => {
    let buf = (stream === 'stdout' ? outBuf : errBuf) + chunk
    let idx
    while ((idx = buf.indexOf('\n')) >= 0) {
      handleLine(buf.slice(0, idx), stream)
      buf = buf.slice(idx + 1)
    }
    if (stream === 'stdout') outBuf = buf
    else errBuf = buf
  }

  child.stdout.on('data', (b) => consume(b.toString('utf8'), 'stdout'))
  child.stderr.on('data', (b) => consume(b.toString('utf8'), 'stderr'))
  child.on('error', (e) => {
    if (active === child) active = null
    if (!cancelled) emit({ type: 'error', message: '无法启动训练进程：' + (e.message || e) })
  })
  child.on('close', (code) => {
    if (outBuf.trim()) handleLine(outBuf, 'stdout')
    if (errBuf.trim()) handleLine(errBuf, 'stderr')
    if (active === child) active = null
    if (cancelled) { emit({ type: 'cancelled' }); return }
    if (doneEvent && code === 0) return
    if (!doneEvent) {
      emit({ type: 'error', message: `训练进程异常退出（退出码 ${code}），请查看日志` })
    }
  })

  return { ok: true, jobId: id }
}

function cancel() {
  if (!active) return false
  cancelled = true
  const pid = active.pid
  try {
    if (process.platform === 'win32' && pid) {
      spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
        .on('error', () => {})
    } else {
      active.kill()
    }
  } catch (e) { /* ignore */ }
  active = null
  return true
}

function isRunning() { return !!active }

module.exports = { checkEnv, start, cancel, isRunning, PROJECT_ROOT, DATASETS_DIR, MODELS_DIR }
