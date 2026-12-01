<script setup>
import { onMounted, onBeforeUnmount, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import OpPalette from './components/OpPalette.vue'
import FlowCanvas from './components/FlowCanvas.vue'
import PreviewPanel from './components/PreviewPanel.vue'
import ParamPanel from './components/ParamPanel.vue'
import VideoBar from './components/VideoBar.vue'
import { api } from './api'
import { state, canvasApi, refreshTemplates } from './store'

const fileInput = ref(null)
const projInput = ref(null)
let pollTimer = null

function sourceLabel() {
  const s = state.source
  if (!s || s.type === 'none') return '未加载数据源'
  const name = (s.name || '').split(/[\\/]/).pop()
  if (s.type === 'video') {
    return `视频 ${name} · ${s.width}×${s.height} · ${Math.round(s.fps || 0)}fps`
  }
  return `图片 ${name} · ${s.width}×${s.height} · ${s.channels} 通道`
}

function pickFile() { fileInput.value && fileInput.value.click() }

async function onFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const res = await api.upload(`/api/source/upload?name=${encodeURIComponent(f.name)}`, f)
    state.source = res
    ElMessage.success(`已加载 ${f.name}`)
  } catch (err) {
    ElMessage.error(err.message)
  }
}

async function loadSource() {
  try { state.source = await api.get('/api/source/state') } catch (e) { /* 静默 */ }
}

function saveProject() {
  const graph = canvasApi.toGraph ? canvasApi.toGraph() : { nodes: [], edges: [] }
  const blob = new Blob([JSON.stringify(graph, null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `vision-project-${Date.now()}.json`
  a.click()
  URL.revokeObjectURL(a.href)
}

function loadProject() { projInput.value && projInput.value.click() }

async function onProjectFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const graph = JSON.parse(await f.text())
    canvasApi.loadGraph(graph)
    ElMessage.success('方案已加载')
  } catch (err) {
    ElMessage.error('方案文件无效: ' + err.message)
  }
}

async function onCrop(rect) {
  try {
    const { value } = await ElMessageBox.prompt('给模板起个名字', '从框选创建模板', {
      confirmButtonText: '创建',
      cancelButtonText: '取消',
      inputValue: `模板${state.templates.length + 1}`
    })
    await api.post('/api/templates/crop', { name: value || '模板', group: '默认', ...rect })
    await refreshTemplates()
    state.cropping = false
    ElMessage.success('模板已创建，可从左侧模板库拖入画布')
  } catch (err) {
    state.cropping = false
    if (err !== 'cancel' && err && err.message) ElMessage.error(err.message)
  }
}

onMounted(async () => {
  try {
    state.operators = await api.get('/api/operators')
    await refreshTemplates()
    await loadSource()
    const graph = await api.get('/api/pipeline')
    if (canvasApi.loadGraph) canvasApi.loadGraph(graph)
  } catch (err) {
    ElMessage.error('初始化失败: ' + err.message)
  }
  pollTimer = setInterval(loadSource, 800)
})

onBeforeUnmount(() => { if (pollTimer) clearInterval(pollTimer) })
</script>

<template>
  <div class="app">
    <header class="topbar">
      <div class="brand">Vision Node<span class="ver">v0.1</span></div>
      <button class="ghost" @click="pickFile">打开图片 / 视频</button>
      <input ref="fileInput" type="file" accept="image/*,video/*" style="display:none" @change="onFile" />
      <div class="source">{{ sourceLabel() }}</div>
      <div class="spacer"></div>
      <button class="ghost" @click="saveProject">保存方案</button>
      <button class="ghost" @click="loadProject">加载方案</button>
      <input ref="projInput" type="file" accept=".json" style="display:none" @change="onProjectFile" />
      <span class="conn"><i :class="{ ok: state.connected }"></i>{{ state.connected ? '已连接' : '未连接' }}</span>
    </header>

    <div class="body">
      <OpPalette />
      <FlowCanvas />
      <aside class="right">
        <PreviewPanel @crop="onCrop" />
        <ParamPanel />
      </aside>
    </div>

    <VideoBar />
  </div>
</template>
