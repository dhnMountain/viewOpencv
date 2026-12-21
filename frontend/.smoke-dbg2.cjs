const { app, BrowserWindow } = require('electron')
const sleep = ms => new Promise(r => setTimeout(r, ms))
app.whenReady().then(async () => {
  const win = new BrowserWindow({ width: 1500, height: 950, show: true, webPreferences: { contextIsolation: true } })
  await win.loadURL('http://127.0.0.1:8848')
  await sleep(3000)
  await win.webContents.executeJavaScript(`(() => { const b = [...document.querySelectorAll('button')].find(x => (x.textContent || '').includes('生成示例')); b && b.click() })()`)
  await sleep(1000)
  const r1 = await win.webContents.executeJavaScript(`(() => {
    const item = [...document.querySelectorAll('.demo-type-item')].find(x => x.textContent.includes('姿态'))
    if (!item) return 'item-not-found'
    item.click()
    return item.querySelector('.demo-type-name')?.textContent.trim()
  })()`)
  await sleep(700)
  const r2 = await win.webContents.executeJavaScript(`(() => {
    const dlg = document.querySelector('.el-dialog')
    const cards = [...dlg.querySelectorAll('.demo-card')].map(c => c.querySelector('input.el-radio__original')?.value)
    const gridCount = dlg.querySelectorAll('.demo-items-grid .demo-card').length
    const onItem = [...dlg.querySelectorAll('.demo-type-item')].filter(x => x.className.includes(' on')).map(x => x.textContent.slice(0, 12))
    return { r1, cards, gridCount, onItem }
  })()`)
  console.log('DBG ' + JSON.stringify(r1) + ' ' + JSON.stringify(r2))
  app.quit()
})
