// 环境配置：依赖检测 / 配置读写 / 构建执行
// 仅在 Windows 下使用；所有检测只读，不改系统环境。
const fs = require('node:fs')
const path = require('node:path')
const { execFile, spawn } = require('node:child_process')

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

function findVS() {
  // 优先 vswhere（VS2017+ 官方定位器），再退回常见安装路径。
  // execFileSync 会阻塞主进程最长 4 秒（期间所有 IPC 冻结），这里改异步
  const candidates = [
    'C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe',
    'C:/Program Files/Microsoft Visual Studio/Installer/vswhere.exe'
  ]
  const runOnce = (exe) => new Promise((resolve) => {
    try {
      execFile(exe, ['-latest', '-products', '*', '-property', 'installationPath'],
        { encoding: 'utf8', timeout: 4000, windowsHide: true }, (err, stdout) => {
          if (err && !stdout) return resolve('')
          const out = String(stdout || '').trim()
          resolve(out ? out.split('\n')[0].trim() : '')
        })
    } catch (e) { resolve('') }
  })
  return (async () => {
    for (const exe of candidates) {
      if (!exists(exe)) continue
      const out = await runOnce(exe)
      if (out) return out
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
  const cmake = await runVersion('cmake', ['--version'])
  const nodeVer = await runVersion('node', ['--version'])
  // Windows 上 npm 是 npm.cmd，execFile 不认；用 shell 让 PATH 解析
  const npmVer = await runVersion(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['--version'])
  const vs = await findVS()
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
        key: 'cmake', name: 'CMake', ok: !!cmake,
        detail: cmake || '未在 PATH 中找到',
        hint: '安装 CMake 并加入 PATH（项目要求 3.16+）'
      },
      {
        key: 'msvc', name: 'MSVC 编译器（Visual Studio）', ok: !!vs,
        detail: vs || '未找到 Visual Studio',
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
  // shell:true 下含空格的参数（如 "Visual Studio 16 2019"）必须加引号，
  // 否则 cmd.exe 会把它拆成多个 token，cmake 报 "Could not create named generator"
  const shellArgs = args.map((a) => /\s/.test(a) ? `"${a}"` : a)
  const child = spawn(cmd, shellArgs, {
    cwd,
    env: cleanEnv(),
    shell: true,
    windowsHide: true
  })
  const push = (buf, stream) => {
    String(buf).split(/\r?\n/).forEach((line) => {
      if (line.trim()) onLog(line, stream)
    })
  }
  child.stdout.on('data', (b) => push(b, 'stdout'))
  child.stderr.on('data', (b) => push(b, 'stderr'))
  child.on('error', (e) => {
    onLog(String(e.message || e), 'stderr')
    onDone(-1)
  })
  child.on('close', (code) => onDone(code == null ? -1 : code))
  return child
}

let activeChild = null
let lastCancelAt_ = 0

// 取消后 taskkill 杀树需要一小段时间，窗口期内拒绝再次构建，
// 防止新旧两个 cmake 并发写 build 目录
function cancelCooldown() {
  return Date.now() - lastCancelAt_ < 800
}

function buildBackend(onLog, onDone) {
  if (activeChild) return { ok: false, error: '已有构建任务在运行' }
  if (cancelCooldown()) return { ok: false, error: '刚刚取消了构建，请稍候再试' }
  const cfg = loadConfig()
  const args = [
    '-S', '.', '-B', 'build', '-G', 'Visual Studio 16 2019', '-A', 'x64',
    `-DOpenCV_DIR=${cfg.opencvDir}`,
    `-DBOOST_ROOT=${cfg.boostRoot}`
  ]
  onLog(`> cmake ${args.map((a) => /\s/.test(a) ? `"${a}"` : a).join(' ')}`, 'cmd')
  activeChild = runCommand('cmake', args, PROJECT_ROOT, onLog, (code) => {
    if (code !== 0) { activeChild = null; return onDone(code, 'configure') }
    onLog('> cmake --build build --config Release', 'cmd')
    activeChild = runCommand('cmake', ['--build', 'build', '--config', 'Release'],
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
