// 诊断：双击加节点后，检查内存中的 nodes/edges、DOM 边数、错误提示
const { app, BrowserWindow } = require('electron')

app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 1500, height: 940, webPreferences: { contextIsolation: true } })
  await win.loadURL('http://127.0.0.1:8848/')
  await new Promise(r => setTimeout(r, 3200))

  const before = await win.webContents.executeJavaScript(`(() => ({
    nodes: window.__vn.nodes.value.length,
    edges: window.__vn.edges.value.length,
    domEdges: document.querySelectorAll('.vue-flow__edge').length
  }))()`)

  await win.webContents.executeJavaScript(`(() => {
    document.querySelectorAll('.op-item')[0].dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    return true
  })()`)

  await new Promise(r => setTimeout(r, 2000))

  const after = await win.webContents.executeJavaScript(`(() => ({
    nodes: window.__vn.nodes.value.length,
    edges: window.__vn.edges.value.length,
    ids: window.__vn.nodes.value.map(n => n.id),
    edgeList: window.__vn.edges.value.map(e => e.source + '->' + e.target),
    domEdges: document.querySelectorAll('.vue-flow__edge').length,
    message: (document.querySelector('.el-message') || {}).innerText || ''
  }))()`)

  console.log('SMOKE3 ' + JSON.stringify({ before, after }))
  app.exit(0)
})

setTimeout(() => { console.log('SMOKE3 TIMEOUT'); app.exit(2) }, 25000)
