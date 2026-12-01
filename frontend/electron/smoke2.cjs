// 交互冒烟：双击算子库第一项 → 应新增节点并自动接到链尾，后端图应同步为 4 节点 3 边
const { app, BrowserWindow } = require('electron')

app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 1500, height: 940, webPreferences: { contextIsolation: true } })
  const errors = []
  win.webContents.on('console-message', (_e, level, msg) => { if (level >= 3) errors.push(msg) })

  try {
    await win.loadURL('http://127.0.0.1:8848/')
  } catch (e) {
    console.log('SMOKE2 LOAD_FAIL ' + e.message)
    app.exit(1)
    return
  }
  await new Promise(r => setTimeout(r, 3500))

  const before = await win.webContents.executeJavaScript(`document.querySelectorAll('.op-node').length`)

  await win.webContents.executeJavaScript(`(() => {
    const el = document.querySelectorAll('.op-item')[0]
    el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    return true
  })()`)

  await new Promise(r => setTimeout(r, 1800))

  const after = await win.webContents.executeJavaScript(`document.querySelectorAll('.op-node').length`)
  const graph = await win.webContents.executeJavaScript(`fetch('/api/pipeline').then(r => r.json())`)

  console.log('SMOKE2 ' + JSON.stringify({
    before,
    after,
    nodes: graph.nodes ? graph.nodes.length : -1,
    edges: graph.edges ? graph.edges.length : -1,
    ops: (graph.nodes || []).map(n => n.op),
    errors: errors.slice(0, 5)
  }))
  app.exit(0)
})

setTimeout(() => { console.log('SMOKE2 TIMEOUT'); app.exit(2) }, 25000)
