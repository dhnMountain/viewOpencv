import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'

import 'element-plus/dist/index.css'
import 'element-plus/theme-chalk/dark/css-vars.css'
import '@vue-flow/core/dist/style.css'
import '@vue-flow/core/dist/theme-default.css'
import '@vue-flow/controls/dist/style.css'

import './styles.css'
import './visionmaster.css'
import App from './App.vue'

document.documentElement.classList.add('dark')

const app = createApp(App)
// Vue 捕获的组件错误（渲染/setup/watch）默认只 console.error(err)，
// Electron 控制台桥接会把它字符串化成 "[object DOMException]" 丢失全部信息；
// 这里统一打印 name/message/stack，让渲染失败可诊断
app.config.errorHandler = (err, _instance, info) => {
  console.error('[vue-error]', info, '|', err && err.name, '|', err && err.message, '|',
                err && err.stack)
}
app.use(ElementPlus, { locale: zhCn }).mount('#app')
