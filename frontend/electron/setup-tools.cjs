// 环境配置：依赖检测 / 配置读写 / 构建执行
// 仅在 Windows 下使用；所有检测只读，不改系统环境。
const fs = require('node:fs')
const path = require('node:path')
const { execFile, spawn } = require('node:child_process')

// ------------------------------------------------------------------
// 子进程输出解码
// Windows 下同一次构建里输出编码并不统一：npm / Vite 输出 UTF-8，
// cmd.exe / MSBuild 的本地化提示是 GBK（代码页 936）。如果按 UTF-8
// 统一解码，中文会变成“閫傜敤浜�”之类的乱码；Vite 的 ANSI 颜色码
// 也会直接显示成 [32m 之类的内容。这里按行取原始字节：先严格按
// UTF-8 解码，失败再回退 GBK，最后去掉 ANSI 转义序列。
// ------------------------------------------------------------------
const ANSI_RE = /\x1b\[[0-9;?]*[ -/]*[@-~]/g
const utf8Strict = new TextDecoder('utf-8', { fatal: true })
let gbkDecoder = null
try { gbkDecoder = new TextDecoder('gbk') } catch (e) { /* 无 GBK 解码器时保持 UTF-8 */ }

function decodeOutputLine(buf) {
  if (!buf.length) return ''
  let text
  try {
    text = utf8Strict.decode(buf)
  } catch (e) {
    try { text = gbkDecoder ? gbkDecoder.decode(buf) : buf.toString('utf8') }
    catch (e2) { text = buf.toString('utf8') }
  }
  return text.replace(ANSI_RE, '')
}

// 把任意分块的输出拼成完整行再解码：既避免 UTF-8 多字节字符被 chunk
// 边界切开，也不会让半行日志各占一条。
function makeLineReader(onLog, stream) {
  let pending = Buffer.alloc(0)
  const emit = (lineBuf) => {
    if (lineBuf.length && lineBuf[lineBuf.length - 1] === 13)
      lineBuf = lineBuf.subarray(0, lineBuf.length - 1)
    const line = decodeOutputLine(lineBuf)
    if (line.trim()) onLog(line, stream)
  }
  return {
    push(buf) {
      pending = pending.length ? Buffer.concat([pending, buf]) : buf
      let idx
      while ((idx = pending.indexOf(10)) >= 0) {
        emit(pending.subarray(0, idx))
        pending = pending.subarray(idx + 1)
      }
    },
    flush() {
      if (!pending.length) return
      emit(pending)
      pending = Buffer.alloc(0)
    }
  }
}

const PROJECT_ROOT = path.resolve(__dirname, '..', '..')
const CONFIG_PATH = path.join(PROJECT_ROOT, 'data', 'build-env.json')

// ------------------------------------------------------------------
// 配置读写
// ------------------------------------------------------------------

function defaultConfig() {
  return {
    opencvDir: process.env.OpenCV_DIR || process.env.OPENCV_DIR || 'D:/opencv/build',
    boostRoot: process.env.BOOST_ROOT || 'E:/libs/boost_1_70_0'
  }
}

function loadConfig() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'))
    return {
      opencvDir: raw.opencvDir || defaultConfig().opencvDir,
      boostRoot: raw.boostRoot || defaultConfig().boostRoot
    }
  } catch (e) {
    return defaultConfig()
  }
}

const ENV_CMD_PATH = path.join(PROJECT_ROOT, 'data', 'build-env.cmd')

// 路径会写进 build-env.cmd 被 cmd.exe 解释，含引号/元字符时可逃逸 set 上下文
// 执行任意命令；白名单只放行路径常见字符
const SAFE_PATH_RE = /^[\w\s:\/\\.()\-+]+$/

function saveConfig(cfg) {
  const data = {
    opencvDir: String(cfg.opencvDir || '').trim().replace(/\\/g, '/'),
    boostRoot: String(cfg.boostRoot || '').trim().replace(/\\/g, '/')
  }
  if (!data.opencvDir || !data.boostRoot) {
    throw new Error('OpenCV_DIR 与 BOOST_ROOT 都不能为空')
  }
  for (const [k, v] of Object.entries(data)) {
    if (!SAFE_PATH_RE.test(v)) {
      throw new Error(`${k} 含不允许的字符（引号、&、|、% 等会被 cmd 解释），请检查路径`)
    }
  }
  fs.mkdirSync(path.dirname(CONFIG_PATH), { recursive: true })
  fs.writeFileSync(CONFIG_PATH, JSON.stringify(data, null, 2) + '\n', 'utf8')

  // 同时生成 batch 环境文件：start.bat / start-app.bat 直接 call，
  // 避免在 cmd 里解析 JSON。
  const cv = opencvInfo(data.opencvDir)
  // vc16/vc17 是主流工具集目录，无条件写进 PATH：本机可能只有其中一个，
  // 但换机器后无需重新跑配置窗口即可用另一个。其它目录按存在与否决定。
  const binDirs = []
  for (const rel of ['x64/vc16/bin', 'x64/vc17/bin']) {
    binDirs.push(path.join(data.opencvDir, rel).split('/').join('\\'))
  }
  for (const rel of ['x64/vc15/bin', 'bin']) {
    const d = path.join(data.opencvDir, rel)
    if (fs.existsSync(d)) binDirs.push(d.split('/').join('\\'))
  }
  const toWin = (p) => p.split('/').join('\\')
  const lines = [
    '@rem 由 setup.bat 配置窗口自动生成，请勿手改',
    `@set "OpenCV_DIR=${toWin(data.opencvDir)}"`,
    `@set "BOOST_ROOT=${toWin(data.boostRoot)}"`
  ]
  if (binDirs.length) lines.push(`@set "PATH=${binDirs.join(';')};%PATH%"`)
  if (cv.dll) lines.push(`@rem OpenCV DLL: ${cv.dll}`)
  fs.writeFileSync(ENV_CMD_PATH, lines.join('\r\n') + '\r\n', 'utf8')

  return data
}

// ------------------------------------------------------------------
// 探测工具
// ------------------------------------------------------------------

function exists(p) {
  try { return fs.existsSync(p) ? p : '' } catch (e) { return '' }
}

function runVersion(exe, args, timeout = 4000) {
  return new Promise((resolve) => {
    try {
      // Windows 上 npm 是 .cmd 批处理，必须走 shell；cmake/node 直接执行即可
      const useShell = process.platform === 'win32' && /\.cmd$/i.test(exe)
      execFile(exe, args, { timeout, windowsHide: true, shell: useShell }, (err, stdout, stderr) => {
        if (err && !stdout) return resolve('')
        const text = String(stdout || stderr || '').trim()
        resolve(text.split('\n')[0].trim())
      })
    } catch (e) {
      resolve('')
    }
  })
}

// 取完整 stdout（reg/powershell 类命令需要多行输出时用）
function execText(exe, args, timeout = 4000) {
  return new Promise((resolve) => {
    try {
      const useShell = process.platform === 'win32' && /\.cmd$/i.test(exe)
      execFile(exe, args, { timeout, windowsHide: true, shell: useShell, encoding: 'utf8' },
        (err, stdout) => resolve(String(stdout || '').trim()))
    } catch (e) {
      resolve('')
    }
  })
}

const VSWHERE_CANDIDATES = [
  'C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe',
  'C:/Program Files/Microsoft Visual Studio/Installer/vswhere.exe'
]

function vswhereExe() {
  for (const p of VSWHERE_CANDIDATES) if (exists(p)) return p
  return ''
}

function findVS() {
  // 优先 vswhere（VS2017+ 官方定位器），再退回常见安装路径。
  // execFileSync 会阻塞主进程最长 4 秒（期间所有 IPC 冻结），这里改异步
  const vswhere = vswhereExe()
  const runOnce = (exe) => execText(exe, ['-latest', '-products', '*', '-property', 'installationPath'])
  return (async () => {
    if (vswhere) {
      const out = await runOnce(vswhere)
      if (out) return out.split(/\r?\n/)[0].trim()
    }
    for (const p of [
      'C:/Program Files (x86)/Microsoft Visual Studio/2019',
      'C:/Program Files/Microsoft Visual Studio/2022',
      'E:/install/VS2019'
    ]) {
      if (exists(p)) return p
    }
    return ''
  })()
}

// installationVersion 主版本 → CMake 生成器名
const VS_GENERATORS = {
  18: 'Visual Studio 18 2026',
  17: 'Visual Studio 17 2022',
  16: 'Visual Studio 16 2019',
  15: 'Visual Studio 15 2017'
}

async function findVsGenerator() {
  // 只认装了 C++ 桌面开发组件（VC.Tools）的实例，避免拿到空壳 VS
  const vswhere = vswhereExe()
  if (vswhere) {
    const ver = await execText(vswhere, [
      '-latest', '-products', '*',
      '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
      '-property', 'installationVersion'
    ])
    const major = parseInt(String(ver).split(/\r?\n/)[0].split('.')[0], 10)
    if (VS_GENERATORS[major]) return VS_GENERATORS[major]
  }
  // vswhere 不可用 / 信息不全时，按常见安装目录兜底
  for (const [dir, major] of [
    ['C:/Program Files/Microsoft Visual Studio/2022', 17],
    ['C:/Program Files (x86)/Microsoft Visual Studio/2019', 16],
    ['E:/install/VS2019', 16],
    ['C:/Program Files (x86)/Microsoft Visual Studio/2017', 15]
  ]) {
    if (exists(dir)) return VS_GENERATORS[major]
  }
  return ''
}

// 持久化的用户/系统 PATH。setup.bat 从资源管理器启动时可能继承旧的 PATH，
// 用户刚把 CMake 装好并写入 PATH 时，process.env.PATH 里还看不到，需要读注册表。
function persistedPath() {
  if (process.platform !== 'win32') return Promise.resolve('')
  const script = [
    '[Console]::OutputEncoding=[Text.Encoding]::UTF8',
    "$u=[Environment]::GetEnvironmentVariable('Path','User')",
    "$m=[Environment]::GetEnvironmentVariable('Path','Machine')",
    "Write-Output ($u + ';' + $m)"
  ].join('; ')
  return execText('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script])
}

// PATH 目录 + 常见独立安装目录 + VS 内置 cmake，逐个检查 cmake.exe
async function findCmake() {
  const onPath = await runVersion('cmake', ['--version'])
  if (onPath) return { cmd: 'cmake', version: onPath, from: 'PATH' }

  const dirs = new Set()
  const addPath = (value) => {
    String(value || '').split(';').forEach((raw) => {
      const dir = raw.trim().replace(/^"|"$/g, '')
      if (dir && !dir.includes('%')) dirs.add(dir) // %VAR% 形式无法直接拼 exe 路径
    })
  }
  addPath(process.env.PATH)
  addPath(process.env.Path)
  addPath(await persistedPath())
  for (const d of [
    'C:/Program Files/CMake/bin',
    'C:/Program Files (x86)/CMake/bin',
    'C:/Qt/Tools/CMake_64/bin',
    'C:/Qt/Tools/CMake/bin'
  ]) dirs.add(d)

  const vswhere = vswhereExe()
  if (vswhere) {
    const vsCmake = await execText(vswhere, ['-latest', '-products', '*', '-find', '**\\CMake\\bin\\cmake.exe'])
    const hit = vsCmake.split(/\r?\n/).map((s) => s.trim()).find(Boolean)
    if (hit) dirs.add(path.dirname(hit))
  }

  for (const dir of dirs) {
    const exe = path.join(dir, 'cmake.exe')
    if (!exists(exe)) continue
    const ver = await runVersion(exe, ['--version'])
    if (ver) return { cmd: exe, version: ver, from: 'detected' }
  }
  return { cmd: '', version: '', from: '' }
}

// build/ 已用的生成器。切换 VS 版本后缓存会与检测结果不一致，需要先清掉
function cachedGenerator() {
  try {
    const txt = fs.readFileSync(path.join(PROJECT_ROOT, 'build', 'CMakeCache.txt'), 'utf8')
    const m = txt.match(/^CMAKE_GENERATOR:INTERNAL=(.+)$/m)
    return m ? m[1].trim() : ''
  } catch (e) { return '' }
}

function clearConfigureCache() {
  try { fs.rmSync(path.join(PROJECT_ROOT, 'build', 'CMakeCache.txt'), { force: true }) } catch (e) { /* ignore */ }
  try { fs.rmSync(path.join(PROJECT_ROOT, 'build', 'CMakeFiles'), { recursive: true, force: true }) } catch (e) { /* ignore */ }
}

function opencvInfo(dir) {
  const root = String(dir || '').replace(/\\/g, '/')
  const config = exists(path.join(root, 'OpenCVConfig.cmake'))
  const include = exists(path.join(root, 'include', 'opencv2', 'core.hpp'))
  // 常见布局：build/x64/vc16/bin、build/bin
  let dll = ''
  for (const rel of ['x64/vc16/bin', 'x64/vc17/bin', 'bin', 'x64/vc15/bin']) {
    const d = path.join(root, rel)
    if (!exists(d)) continue
    try {
      const hit = fs.readdirSync(d).find((f) => /^opencv_world\d+\.dll$/i.test(f))
      if (hit) { dll = path.join(d, hit).replace(/\\/g, '/'); break }
    } catch (e) { /* ignore */ }
  }
  let version = ''
  const verFile = exists(path.join(root, 'OpenCVConfig-version.cmake'))
  if (verFile) {
    try {
      const txt = fs.readFileSync(verFile, 'utf8')
      const m = txt.match(/set\(OpenCV_VERSION\s+"?([\d.]+)"?/i)
      if (m) version = m[1]
    } catch (e) { /* ignore */ }
  }
  return { dir: root, configOk: !!config, includeOk: !!include, dll, version }
}

function boostInfo(dir) {
  const root = String(dir || '').replace(/\\/g, '/')
  return {
    dir: root,
    beastOk: !!exists(path.join(root, 'boost', 'beast.hpp'))
  }
}

// ------------------------------------------------------------------
// 依赖检测（全部只读）
// ------------------------------------------------------------------

async function detect() {
  const cfg = loadConfig()
  const cmake = await findCmake()
  const nodeVer = await runVersion('node', ['--version'])
  // Windows 上 npm 是 npm.cmd，execFile 不认；用 shell 让 PATH 解析
  const npmVer = await runVersion(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['--version'])
  const vs = await findVS()
  const generator = await findVsGenerator()
  const cv = opencvInfo(cfg.opencvDir)
  const bs = boostInfo(cfg.boostRoot)

  const electronExe = path.join(PROJECT_ROOT, 'frontend', 'node_modules', 'electron', 'dist', 'electron.exe')
  const exe = path.join(PROJECT_ROOT, 'build', 'bin', 'vision_node.exe')
  const webIndex = path.join(PROJECT_ROOT, 'web', 'index.html')

  // 每项：ok / name / detail / hint
  return {
    checkedAt: new Date().toISOString(),
    items: [
      {
        key: 'cmake', name: 'CMake', ok: !!cmake.version,
        detail: cmake.version
          ? (cmake.from === 'PATH' ? cmake.version : `${cmake.version} · ${cmake.cmd}`)
          : '未找到（已检查 PATH、常见安装目录和 VS 内置版本）',
        hint: '安装 CMake 3.16+（推荐独立安装版）并加入 PATH'
      },
      {
        key: 'msvc', name: 'MSVC 编译器（Visual Studio）', ok: !!generator,
        detail: generator
          ? `${generator}${vs ? ' · ' + vs : ''}`
          : (vs ? `${vs} · 缺少 C++ 桌面开发组件` : '未找到 Visual Studio'),
        hint: '安装 VS2019/2022 的「使用 C++ 的桌面开发」组件'
      },
      {
        key: 'opencv', name: 'OpenCV（opencv_world）',
        ok: cv.configOk && cv.includeOk,
        detail: cv.configOk && cv.includeOk
          ? `${cv.version || '未知版本'} · ${cv.dir}`
          : `路径 ${cv.dir || '(空)'} 缺少 OpenCVConfig.cmake 或 opencv2/core.hpp`,
        hint: '在下方设置 OpenCV_DIR 为包含 OpenCVConfig.cmake 的 build 目录'
      },
      {
        key: 'opencvDll', name: 'OpenCV 运行时 DLL', ok: !!cv.dll,
        detail: cv.dll || '未找到 opencv_world*.dll',
        hint: '构建时会自动把 DLL 拷到 build/bin/；也可手动检查 OpenCV bin 目录'
      },
      {
        key: 'boost', name: 'Boost.Beast', ok: bs.beastOk,
        detail: bs.beastOk ? bs.dir : `路径 ${bs.dir || '(空)'} 缺少 boost/beast.hpp`,
        hint: '在下方设置 BOOST_ROOT 为包含 boost/ 目录的根路径'
      },
      {
        key: 'node', name: 'Node.js', ok: !!nodeVer,
        detail: nodeVer || '未在 PATH 中找到',
        hint: '安装 Node.js 并加入 PATH'
      },
      {
        key: 'npm', name: 'npm', ok: !!npmVer,
        detail: npmVer || '未在 PATH 中找到',
        hint: 'npm 随 Node.js 一起安装'
      },
      {
        key: 'electron', name: 'Electron（配置窗口自身）', ok: !!exists(electronExe),
        detail: exists(electronExe) ? electronExe : '未安装',
        hint: '在项目根运行 setup.bat 会自动安装前端依赖'
      },
      {
        key: 'backend', name: '后端可执行文件', ok: !!exists(exe),
        detail: exists(exe) ? exe : '尚未构建',
        hint: '点击下方「构建后端」生成 build/bin/vision_node.exe'
      },
      {
        key: 'frontend', name: '前端产物', ok: !!exists(webIndex),
        detail: exists(webIndex) ? webIndex : '尚未构建',
        hint: '点击下方「构建前端」生成 web/index.html'
      }
    ],
    config: cfg
  }
}

// ------------------------------------------------------------------
// 构建执行（spawn 流式输出）
// ------------------------------------------------------------------

// 清掉大小写重复的代理变量，避免 MSBuild 的 ArgumentException
function cleanEnv(extra) {
  const env = { ...process.env }
  for (const k of Object.keys(env)) {
    if (['HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'].includes(k)) delete env[k]
  }
  const cfg = loadConfig()
  env.OpenCV_DIR = cfg.opencvDir
  env.BOOST_ROOT = cfg.boostRoot
  if (extra) Object.assign(env, extra)
  return env
}

// 执行一条命令，逐行推送日志。onLog(line, stream) / onDone(code)
function runCommand(cmd, args, cwd, onLog, onDone) {
  // shell:true 下含空格的参数（如 "Visual Studio 17 2022"）必须加引号，
  // 否则 cmd.exe 会把它拆成多个 token，cmake 报 "Could not create named generator"；
  // 命令本身也可能是带空格的完整路径（如 VS 内置 cmake.exe），同样要加引号
  const shellArgs = args.map((a) => /\s/.test(a) ? `"${a}"` : a)
  const cmdLine = /\s/.test(cmd) ? `"${cmd}"` : cmd
  const child = spawn(cmdLine, shellArgs, {
    cwd,
    env: cleanEnv(),
    shell: true,
    windowsHide: true
  })
  const outReader = makeLineReader(onLog, 'stdout')
  const errReader = makeLineReader(onLog, 'stderr')
  child.stdout.on('data', (b) => outReader.push(b))
  child.stderr.on('data', (b) => errReader.push(b))
  child.on('error', (e) => {
    onLog(String(e.message || e), 'stderr')
    onDone(-1)
  })
  child.on('close', (code) => {
    outReader.flush()
    errReader.flush()
    onDone(code == null ? -1 : code)
  })
  return child
}

let activeChild = null
let lastCancelAt_ = 0

// 取消后 taskkill 杀树需要一小段时间，窗口期内拒绝再次构建，
// 防止新旧两个 cmake 并发写 build 目录
function cancelCooldown() {
  return Date.now() - lastCancelAt_ < 800
}

async function buildBackend(onLog, onDone) {
  if (activeChild) return { ok: false, error: '已有构建任务在运行' }
  if (cancelCooldown()) return { ok: false, error: '刚刚取消了构建，请稍候再试' }

  const cmake = await findCmake()
  if (!cmake.cmd) {
    return { ok: false, error: '未找到 CMake，请安装 CMake 3.16+ 并加入 PATH 后重试' }
  }
  const generator = await findVsGenerator()
  if (!generator) {
    return { ok: false, error: '未找到带 C++ 桌面开发组件的 Visual Studio，无法确定 CMake 生成器' }
  }

  // 换了 VS 版本后 build/ 缓存里的生成器会与当前检测结果冲突，先清缓存再配置
  const cached = cachedGenerator()
  if (cached && cached !== generator) {
    onLog(`[信息] build/ 原生成器为「${cached}」，当前为「${generator}」，清理 CMake 缓存后重新配置`, 'stdout')
    clearConfigureCache()
  }

  const cfg = loadConfig()
  const args = [
    '-S', '.', '-B', 'build', '-G', generator, '-A', 'x64',
    `-DOpenCV_DIR=${cfg.opencvDir}`,
    `-DBOOST_ROOT=${cfg.boostRoot}`
  ]
  const shownCmd = /\s/.test(cmake.cmd) ? `"${cmake.cmd}"` : cmake.cmd
  onLog(`[信息] CMake：${cmake.version}（${cmake.cmd}）`, 'stdout')
  onLog(`[信息] 生成器：${generator}`, 'stdout')
  onLog(`> ${shownCmd} ${args.map((a) => /\s/.test(a) ? `"${a}"` : a).join(' ')}`, 'cmd')
  activeChild = runCommand(cmake.cmd, args, PROJECT_ROOT, onLog, (code) => {
    if (code !== 0) { activeChild = null; return onDone(code, 'configure') }
    onLog(`> ${shownCmd} --build build --config Release`, 'cmd')
    activeChild = runCommand(cmake.cmd, ['--build', 'build', '--config', 'Release'],
      PROJECT_ROOT, onLog, (c) => { activeChild = null; onDone(c, 'build') })
  })
  return { ok: true }
}

function buildFrontend(onLog, onDone) {
  if (activeChild) return { ok: false, error: '已有构建任务在运行' }
  if (cancelCooldown()) return { ok: false, error: '刚刚取消了构建，请稍候再试' }
  const frontend = path.join(PROJECT_ROOT, 'frontend')
  const needsInstall = !exists(path.join(frontend, 'node_modules', 'electron', 'dist', 'electron.exe'))
  const step = (next) => {
    if (next === 'install') {
      onLog('> npm install', 'cmd')
      activeChild = runCommand('npm', ['install'], frontend, onLog, (code) => {
        if (code !== 0) { activeChild = null; return onDone(code, 'install') }
        step('build')
      })
    } else {
      onLog('> npm run build', 'cmd')
      activeChild = runCommand('npm', ['run', 'build'], frontend, onLog, (code) => {
        activeChild = null
        onDone(code, 'build')
      })
    }
  }
  step(needsInstall ? 'install' : 'build')
  return { ok: true }
}

function cancelBuild() {
  if (!activeChild) return false
  const pid = activeChild.pid
  try {
    // shell:true 时 activeChild 只是 cmd.exe 外壳，kill() 杀不掉 cmake/msbuild
    // 孙进程，会留下继续写 build 目录的孤儿。用 taskkill 杀整棵进程树
    if (process.platform === 'win32' && pid) {
      spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
        .on('error', () => {})
    } else {
      activeChild.kill()
    }
  } catch (e) { /* ignore */ }
  activeChild = null
  lastCancelAt_ = Date.now()
  return true
}

module.exports = {
  PROJECT_ROOT,
  CONFIG_PATH,
  loadConfig,
  saveConfig,
  detect,
  buildBackend,
  buildFrontend,
  cancelBuild
}
