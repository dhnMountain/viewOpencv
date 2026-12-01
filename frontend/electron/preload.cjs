const { contextBridge, ipcRenderer } = require('electron')

// 渲染进程只能通过这里暴露的窄接口操作窗口，避免开 nodeIntegration
contextBridge.exposeInMainWorld('vnWin', {
  minimize: () => ipcRenderer.send('win:minimize'),
  toggleMax: () => ipcRenderer.send('win:toggle-max'),
  close: () => ipcRenderer.send('win:close'),
  onState: (cb) => {
    ipcRenderer.on('win:state', (_e, maximized) => cb(!!maximized))
  }
})
