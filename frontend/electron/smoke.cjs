// 冒烟测试：隐藏窗口加载页面，收集控制台错误与关键 DOM 状态
const { app, BrowserWindow } = require('electron')

const URL = process.env.SMOKE_URL || 'http://127.0.0.1:8848/'
const errors = []

app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 1500, height: 940, webPreferences: { contextIsolation: true } })

  win.webContents.on('console-message', (_e, level, message) => {
    if (level >= 3) errors.push(message)
  })
  win.webContents.on('did-fail-load', (_e, code, desc) => {
    errors.push(`did-fail-load ${code} ${desc}`)
  })

  try {
    await win.loadURL(URL)
  } catch (e) {
    errors.push('loadURL: ' + e.message)
  }

  await new Promise(r => setTimeout(r, 4000))

  const result = await win.webContents.executeJavaScript(`(() => ({
    title: document.title,
    hasFlow: !!document.querySelector('.vue-flow'),
    paletteItems: document.querySelectorAll('.op-item').length,
    nodes: document.querySelectorAll('.op-node').length,
    handles: document.querySelectorAll('.vue-flow__handle').length,
    tabs: document.querySelectorAll('.el-tabs__item').length,
    conn: (document.querySelector('.conn') || {}).textContent || '',
    bodyText: (document.body.innerText || '').slice(0, 200)
  }))()`).catch(e => ({ error: e.message }))

  console.log('SMOKE_RESULT ' + JSON.stringify(result))
  console.log('SMOKE_ERRORS ' + JSON.stringify(errors.slice(0, 10)))
  app.exit(errors.length ? 1 : 0)
})

setTimeout(() => { console.log('SMOKE_TIMEOUT'); app.exit(2) }, 20000)
