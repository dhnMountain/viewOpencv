// 验证：① UI 改参 → PATCH 生效；② 点击模板卡片 → 新增 template_match 节点并绑定模板
const { app, BrowserWindow } = require('electron')

const sleep = (ms) => new Promise(r => setTimeout(r, ms))

app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 1500, height: 940, webPreferences: { contextIsolation: true } })
  const errors = []
  win.webContents.on('console-message', (_e, level, msg) => { if (level >= 3) errors.push(msg) })

  await win.loadURL('http://127.0.0.1:8848/')
  await sleep(3200)

  // ① 走节点自身的 onParam（滑块同款路径）
  await win.webContents.executeJavaScript(`(() => {
    const n = window.__vn.nodes.value.find(x => x.data.op === 'gaussian')
    if (!n) return false
    n.data.onParam({ sigma: 2.5 })
    return true
  })()`)
  await sleep(700)
  const g1 = await win.webContents.executeJavaScript(`fetch('/api/pipeline').then(r => r.json())`)
  const gauss = (g1.nodes || []).find(n => n.op === 'gaussian')

  // ② 切到模板页，点击第一个模板卡片
  await win.webContents.executeJavaScript(`(() => {
    const tabs = document.querySelectorAll('.el-tabs__item')
    if (tabs[1]) tabs[1].click()
    return tabs.length
  })()`)
  await sleep(600)
  const clicked = await win.webContents.executeJavaScript(`(() => {
    const card = document.querySelector('.tpl-card')
    if (!card) return false
    card.click()
    return true
  })()`)
  await sleep(1200)

  const g2 = await win.webContents.executeJavaScript(`fetch('/api/pipeline').then(r => r.json())`)
  const last = (g2.nodes || [])[g2.nodes.length - 1]

  console.log('SMOKE4 ' + JSON.stringify({
    sigma: gauss ? gauss.params.sigma : null,
    templateClicked: clicked,
    nodeCount: (g2.nodes || []).length,
    edgeCount: (g2.edges || []).length,
    lastOp: last ? last.op : null,
    lastAsset: last && last.params ? last.params.asset : null,
    errors: errors.slice(0, 5)
  }))
  app.exit(0)
})

setTimeout(() => { console.log('SMOKE4 TIMEOUT'); app.exit(2) }, 30000)
