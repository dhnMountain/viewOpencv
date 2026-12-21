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

// 标注训练接口（主窗口用）：环境检测 / 启动 Python worker / 取消 / 事件流
contextBridge.exposeInMainWorld('vnTrain', {
  checkEnv: () => ipcRenderer.invoke('train:env'),
  start: (opts) => ipcRenderer.invoke('train:start', opts),
  cancel: () => ipcRenderer.invoke('train:cancel'),
  onEvent: (cb) => {
    const handler = (_e, ev) => cb(ev)
    ipcRenderer.on('train:event', handler)
    return () => ipcRenderer.removeListener('train:event', handler)
  }
})

// 环境配置窗口专用接口（独立于后端 HTTP API）。
// 只在 VN_SETUP=1（setup.bat 启动的配置窗口）下暴露，
// 主窗口拿不到这个桥，缩小潜在暴露面
if (process.env.VN_SETUP === '1') {
  contextBridge.exposeInMainWorld('vnSetup', {
    detect: () => ipcRenderer.invoke('setup:detect'),
    getConfig: () => ipcRenderer.invoke('setup:get-config'),
    saveConfig: (cfg) => ipcRenderer.invoke('setup:save-config', cfg),
    buildBackend: () => ipcRenderer.invoke('setup:build-backend'),
    buildFrontend: () => ipcRenderer.invoke('setup:build-frontend'),
    cancelBuild: () => ipcRenderer.invoke('setup:cancel-build'),
    launchApp: () => ipcRenderer.invoke('setup:launch-app'),
    pickDirectory: () => ipcRenderer.invoke('setup:pick-dir'),
    onLog: (cb) => {
      ipcRenderer.on('setup:log', (_e, payload) => cb(payload))
    },
    onBuildDone: (cb) => {
      ipcRenderer.on('setup:build-done', (_e, payload) => cb(payload))
    }
  })
}
