const { app, BrowserWindow } = require('electron')
const fs = require('node:fs')
const path = require('node:path')

app.whenReady().then(async () => {
  const win = new BrowserWindow({
    show: false,
    width: 1500,
    height: 940,
    backgroundColor: '#101218',
    webPreferences: { contextIsolation: true, backgroundThrottling: false, offscreen: true }
  })
  await win.loadURL('http://127.0.0.1:8848/')
  await new Promise(r => setTimeout(r, 5000))
  console.log('READY')
  const img = await win.webContents.capturePage()
  const out = process.env.VN_SHOT ||
    path.join(__dirname, '..', '..', 'docs', 'ui-screenshot.png')
  fs.writeFileSync(out, img.toPNG())
  console.log('CAPTURED ' + out)
  app.exit(0)
})

setTimeout(() => { console.log('CAPTURE TIMEOUT'); app.exit(2) }, 25000)
