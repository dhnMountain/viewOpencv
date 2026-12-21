const { app, BrowserWindow, shell, ipcMain, dialog } = require('electron')
const { spawn } = require('node:child_process')
const path = require('node:path')
const http = require('node:http')
const fs = require('node:fs')
const setupTools = require('./setup-tools.cjs')
const trainTools = require('./train-tools.cjs')

const PORT = 8848
const SMOKE = process.env.VN_SMOKE === '1'
const SETUP = process.env.VN_SETUP === '1' || process.argv.includes('--setup')
let backend = null

function ping(cb) {
  // destroy() 会同时触发 timeout 与 error，幂等保护防止回调双触发
  let done = false
  const finish = (ok) => { if (!done) { done = true; cb(ok) } }
  const req = http.get(
    { host: '127.0.0.1', port: PORT, path: '/api/health', timeout: 800 },
    (res) => { res.resume(); finish(res.statusCode === 200) }
  )
  req.on('error', () => finish(false))
  req.on('timeout', () => { req.destroy(); finish(false) })
}

function waitServer(cb, tries = 80) {
  ping((ok) => {
    if (ok) return cb(true)
    if (tries <= 0) return cb(false)
    setTimeout(() => waitServer(cb, tries - 1), 250)
  })
}

function projectRoot() {
  if (app.isPackaged) return process.resourcesPath
  return path.join(__dirname, '..', '..')
}

// 从 OpenCV_DIR 环境变量推导 bin 目录，注入子进程 PATH。
// 构建时 CMake 已把 Release DLL 拷到 exe 同目录，这里是双保险：
// 换机器即使 DLL 没拷成功，只要设了 OpenCV_DIR 也能启动。
function backendEnv() {
  const env = { ...process.env }
  const dir = env.OpenCV_DIR || env.OPENCV_DIR
  if (!dir) return env
  const bins = [
    path.join(dir, 'x64', 'vc16', 'bin'),
    path.join(dir, 'x64', 'vc17', 'bin'),
    path.join(dir, 'bin'),
    path.join(dir, '..', 'bin')
  ].filter((p) => fs.existsSync(p))
  if (bins.length) env.PATH = [...bins, env.PATH || ''].join(path.delimiter)
  return env
}

function startBackend() {
  const root = projectRoot()
  const exe = path.join(root, 'build', 'bin', 'vision_node.exe')
  if (!fs.existsSync(exe)) {
    console.error('[electron] backend not found:', exe)
    return
  }
  backend = spawn(exe, ['--port', String(PORT), '--web', path.join(root, 'web')], {
    cwd: root,
    stdio: 'ignore',
    windowsHide: true,
    env: backendEnv()
  })
  // 无 error 监听时 spawn 失败（exe 损坏/被占用）会变成未捕获异常
  backend.on('error', (e) => {
    console.error('[electron] backend spawn failed:', e.message)
    backend = null
  })
  backend.on('exit', () => { backend = null })
}

const LAYOUT_MIN_WIDTH = 1180

// 高 DPI / 小屏时 BrowserWindow 的 DIP 宽度可能只有 640 左右，而主界面
// （算子库 302 + 右侧面板 478 + 画布）至少需要约 1180 CSS px。按窗口宽度
// 自动缩放页面，让完整布局回到屏幕内；窗口够宽时保持 100%。
function fitWindowZoom(win) {
  if (!win || win.isDestroyed()) return
  // 用渲染进程的 innerWidth 反推“100% 缩放时的 CSS 宽度”：
  // innerWidth 已包含当前 zoom，乘回去得到 base。高 DPI 下 getContentBounds()
  // 可能仍返回物理像素，不能直接用来算缩放。
  win.webContents.executeJavaScript('window.innerWidth').then((innerWidth) => {
    if (!win || win.isDestroyed()) return
    try {
      const cur = win.webContents.getZoomFactor() || 1
      const base = Math.max(1, Number(innerWidth) * cur)
      const zoom = Math.max(0.5, Math.min(1, base / LAYOUT_MIN_WIDTH))
      if (Math.abs(zoom - cur) > 0.01) win.webContents.setZoomFactor(zoom)
    } catch (e) { /* 页面未就绪时忽略 */ }
  }).catch(() => {})
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1500,
    height: 940,
    minWidth: 1180,
    minHeight: 720,
    show: !SMOKE,
    backgroundColor: '#101218',
    icon: path.join(__dirname, 'icon.ico'),   // 自绘节点图图标，不用 Electron 默认图标
    frame: false,          // 自绘标题栏，边框与按钮跟随主题
    titleBarStyle: 'hidden',
    autoHideMenuBar: true,
    title: 'Vision Node',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      preload: path.join(__dirname, 'preload.cjs')
    }
  })

  const pushWinState = () => {
    if (!win.isDestroyed()) win.webContents.send('win:state', win.isMaximized())
  }
  win.on('maximize', pushWinState)
  win.on('unmaximize', pushWinState)
  let zoomTimer = null
  win.on('resize', () => {
    clearTimeout(zoomTimer)
    zoomTimer = setTimeout(() => fitWindowZoom(win), 120)
  })

  win.loadURL(`http://127.0.0.1:${PORT}/`)

  // 渲染进程 console 转发到主进程 stdout：排查"界面正常但数据没加载"这类问题时
  // 能直接看到前端报错（fetch 失败、JS 异常等）。level: 1=log 2=warn 3=error
  win.webContents.on('console-message', (_e, level, message, line, sourceId) => {
    if (level >= 1 && !/Electron Security Warning/.test(message))
      console.log(`[renderer:${level}] ${message} (${sourceId}:${line})`)
  })

  win.webContents.on('did-finish-load', () => {
    fitWindowZoom(win)
    if (SMOKE) {
      console.log('[smoke] page loaded')
      // 诊断注入：在渲染进程里直测 localStorage / operators fetch
      win.webContents
        .executeJavaScript(`(async () => {
          const out = [];
          try { localStorage.getItem('vn.schemes'); out.push('localStorage ok'); }
          catch (e) { out.push('localStorage FAIL: ' + e.name + ': ' + e.message); }
          try { const r = await fetch('/api/operators'); const d = await r.json(); out.push('operators ' + r.status + ' n=' + d.length); }
          catch (e) { out.push('fetch FAIL: ' + e.name + ': ' + e.message); }
          return out.join(' | ');
        })()`)
        .then((r) => console.log('[smoke] diag:', r))
        .catch((e) => console.error('[smoke] diag error:', e.message))
      // 等渲染稳定后截整屏，供 UI 审计；隐藏窗口截图前关掉动画防止 el-drawer 停在半路
      setTimeout(async () => {
        try {
          await win.webContents.insertCSS('*{transition:none!important;animation:none!important}')
          const img = await win.webContents.capturePage()
          fs.writeFileSync(path.join(projectRoot(), 'tools', 'ui_smoke.png'), img.toPNG())
          console.log('[smoke] screenshot saved tools/ui_smoke.png')
        } catch (e) {
          console.error('[smoke] capture failed:', e.message)
        }
        app.quit()
      }, 2200)
    }
  })
  win.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[electron] load failed', code, desc)
    if (SMOKE) app.exit(1)
  })

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//.test(url)) shell.openExternal(url)
    return { action: 'deny' }
  })
}

// 环境配置窗口：加载本地 setup.html，不依赖后端服务
function createSetupWindow() {
  const win = new BrowserWindow({
    width: 1060,
    height: 780,
    minWidth: 860,
    minHeight: 620,
    show: !SMOKE,
    backgroundColor: '#101218',
    icon: path.join(__dirname, 'icon.ico'),
    frame: false,
    titleBarStyle: 'hidden',
    autoHideMenuBar: true,
    title: '环境配置 - Vision Node',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      preload: path.join(__dirname, 'preload.cjs')
    }
  })
  const setupHtml = path.join(projectRoot(), 'web', 'setup.html')
  win.loadFile(setupHtml)
  win.webContents.on('did-finish-load', () => {
    if (SMOKE) {
      console.log('[smoke] setup page loaded')
      // 让页面先渲染，再执行 IPC 检测；把结果打到 console 供自动化验收
      setTimeout(async () => {
        try {
          const r = await setupTools.detect()
          console.log('[smoke] detect ok=' + r.items.filter((i) => i.ok).length + '/' + r.items.length)
          console.log('[smoke] config=' + JSON.stringify(r.config))
        } catch (e) {
          console.error('[smoke] detect failed:', e.message)
          app.exit(1)
        }
        app.quit()
      }, 500)
    }
  })
  win.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[electron] setup page load failed', code, desc)
    if (SMOKE) app.exit(1)
  })
  return win
}

// 标注训练 IPC：与 setup 类似，但由普通主窗口调用
function registerTrainIPC() {
  ipcMain.handle('train:env', () => trainTools.checkEnv())
  ipcMain.handle('train:start', (e, opts) => {
    const wc = e.sender
    return trainTools.start(opts, (ev) => {
      if (wc && !wc.isDestroyed()) wc.send('train:event', ev)
    })
  })
  ipcMain.handle('train:cancel', () => ({ ok: trainTools.cancel() }))
}

// setup 模式的 IPC handlers
function registerSetupIPC() {
  ipcMain.handle('setup:detect', () => setupTools.detect())
  ipcMain.handle('setup:get-config', () => setupTools.loadConfig())
  ipcMain.handle('setup:save-config', (_e, cfg) => {
    try { return { ok: true, config: setupTools.saveConfig(cfg) } }
    catch (err) { return { ok: false, error: String(err.message || err) } }
  })
  ipcMain.handle('setup:pick-dir', async () => {
    const r = await dialog.showOpenDialog({ properties: ['openDirectory'] })
    return r.canceled ? '' : r.filePaths[0]
  })

  const runBuild = (fn) => (_e) => {
    const win = BrowserWindow.getAllWindows()[0]
    const sendLog = (line, stream) => {
      if (win && !win.isDestroyed()) win.webContents.send('setup:log', { line, stream })
    }
    const result = fn(sendLog, (code, stage) => {
      if (win && !win.isDestroyed()) {
        win.webContents.send('setup:build-done', { code, stage, ok: code === 0 })
      }
    })
    return result
  }
  ipcMain.handle('setup:build-backend', runBuild(setupTools.buildBackend))
  ipcMain.handle('setup:build-frontend', runBuild(setupTools.buildFrontend))
  ipcMain.handle('setup:cancel-build', () => ({ ok: setupTools.cancelBuild() }))
  ipcMain.handle('setup:launch-app', () => {
    // 重新以普通模式启动应用：新开一个 Electron 进程，本窗口退出
    const exe = process.execPath
    const child = spawn(exe, [path.join(__dirname, '..')], {
      cwd: projectRoot(),
      env: { ...process.env, VN_SETUP: '' },
      stdio: 'ignore',
      windowsHide: true
    })
    child.on('error', () => {})
    setTimeout(() => app.quit(), 300)
    return { ok: true }
  })
}

app.whenReady().then(() => {
  // 窗口控制按钮（自绘标题栏用）
  const winOf = (e) => BrowserWindow.fromWebContents(e.sender)
  ipcMain.on('win:minimize', (e) => { const w = winOf(e); if (w) w.minimize() })
  ipcMain.on('win:toggle-max', (e) => {
    const w = winOf(e)
    if (!w) return
    if (w.isMaximized()) w.unmaximize()
    else w.maximize()
  })
  ipcMain.on('win:close', (e) => { const w = winOf(e); if (w) w.close() })

  if (SETUP) {
    registerSetupIPC()
    createSetupWindow()
    return
  }

  registerTrainIPC()

  ping((running) => {
    if (!running) startBackend()
    waitServer((ok) => {
      if (!ok) console.error('[electron] backend failed to start')
      createWindow()
    })
  })

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit()
})

app.on('before-quit', () => {
  if (backend) {
    try { backend.kill() } catch (e) {}
    backend = null
  }
})
