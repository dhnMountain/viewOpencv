import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'

import 'element-plus/dist/index.css'
import 'element-plus/theme-chalk/dark/css-vars.css'
import './styles.css'
import SetupApp from './SetupApp.vue'

document.documentElement.classList.add('dark')

createApp(SetupApp).use(ElementPlus, { locale: zhCn }).mount('#app')
