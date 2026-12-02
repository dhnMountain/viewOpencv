const { app, BrowserWindow, shell, ipcMain } = require('electron')
const { spawn } = require('node:child_process')
const path = require('node:path')
const http = require('node:http')
const fs = require('node:fs')

const PORT = 8848
const SMOKE = process.env.VN_SMOKE === '1'
let backend = null

function ping(cb) {
  const req = http.get(
    { host: '127.0.0.1', port: PORT, path: '/api/health', timeout: 800 },
    (res) => { res.resume(); cb(res.statusCode === 200) }
  )
  req.on('error', () => cb(false))
  req.on('timeout', () => { req.destroy(); cb(false) })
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
    windowsHide: true
  })
  backend.on('exit', () => { backend = null })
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

  win.loadURL(`http://127.0.0.1:${PORT}/`)

  win.webContents.on('did-finish-load', () => {
    if (SMOKE) {
      console.log('[smoke] page loaded')
      setTimeout(() => app.quit(), 1200)
    }
  })
  win.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[electron] load failed', code, desc)
    if (SMOKE) app.exit(1)
  })

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('http')) shell.openExternal(url)
    return { action: 'deny' }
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
