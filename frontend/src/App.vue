<script setup>
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Check, Delete, Download, Upload, VideoPlay, VideoPause, Picture, Star, StarFilled, Setting, Aim } from '@element-plus/icons-vue'
import OpPalette from './components/OpPalette.vue'
import FlowCanvas from './components/FlowCanvas.vue'
import PreviewPanel from './components/PreviewPanel.vue'
import ParamPanel from './components/ParamPanel.vue'
import SystemPanel from './components/SystemPanel.vue'
import GeometryPanel from './components/GeometryPanel.vue'
import VideoBar from './components/VideoBar.vue'
import NodeFloatWindow from './components/NodeFloatWindow.vue'
import { api } from './api'
import { iconOf } from './opIcons'
import {
  state, nodes, canvasApi, refreshTemplates, nodeWindows,
  isNodeWindowOpen, toggleNodeWindow
} from './store'

const projInput = ref(null)
const maximized = ref(false)
const pinnedRight = ref(localStorage.getItem('vn.previewPin') === '1')
const showSystem = ref(false)
const showGeom = ref(false)
let pollTimer = null

/* ---------------- 窗口控制（自绘标题栏） ---------------- */
function winMin() { if (window.vnWin) window.vnWin.minimize() }
function winMax() { if (window.vnWin) window.vnWin.toggleMax() }
function winClose() { if (window.vnWin) window.vnWin.close() }

/* ---------------- 方案管理 ---------------- */
const SCHEME_KEY = 'vn.schemes'
const ACTIVE_KEY = 'vn.activeScheme'

function readSchemes() {
  try { return JSON.parse(localStorage.getItem(SCHEME_KEY) || '[]') } catch (e) { return [] }
}
const schemes = ref(readSchemes())
const activeId = ref(localStorage.getItem(ACTIVE_KEY) || '')
const activeScheme = computed(() => schemes.value.find(s => s.id === activeId.value) || null)

function persist() {
  localStorage.setItem(SCHEME_KEY, JSON.stringify(schemes.value))
  localStorage.setItem(ACTIVE_KEY, activeId.value || '')
}

function newId() { return `s${Date.now().toString(36)}` }
function emptyGraph() { return { nodes: [], edges: [] } }

function currentGraph() {
  return (canvasApi.toGraph && canvasApi.toGraph()) || emptyGraph()
}

function saveScheme(silent) {
  const graph = currentGraph()
  if (!activeScheme.value) {
    const s = { id: newId(), name: `方案 ${schemes.value.length + 1}`, graph, updatedAt: Date.now() }
    schemes.value.push(s)
    activeId.value = s.id
  } else {
    activeScheme.value.graph = graph
    activeScheme.value.updatedAt = Date.now()
  }
  persist()
  if (!silent) ElMessage.success('方案已保存')
}

async function createScheme() {
  try {
    const { value } = await ElMessageBox.prompt('给方案起个名字', '新建方案', {
      confirmButtonText: '创建',
      cancelButtonText: '取消',
      inputValue: `方案 ${schemes.value.length + 1}`
    })
    if (activeScheme.value) saveScheme(true)
    const name = (value || '').trim() || `方案 ${schemes.value.length + 1}`
    const s = { id: newId(), name, graph: emptyGraph(), updatedAt: Date.now() }
    schemes.value.push(s)
    activeId.value = s.id
    persist()
    if (canvasApi.loadGraph) canvasApi.loadGraph(s.graph)
    ElMessage.success(`已创建「${name}」`)
  } catch (e) { /* 用户取消 */ }
}

function switchScheme(id) {
  if (!id || id === activeId.value) return
  saveScheme(true)             // 先把当前画布存回旧方案，避免丢失
  activeId.value = id
  persist()
  const s = schemes.value.find(x => x.id === id)
  if (s && canvasApi.loadGraph) canvasApi.loadGraph(s.graph)
}

async function removeScheme() {
  if (!activeScheme.value) {
    ElMessage.info('当前没有方案')
    return
  }
  try {
    await ElMessageBox.confirm(`删除方案「${activeScheme.value.name}」？此操作不可撤销。`, '删除方案', {
      type: 'warning',
      confirmButtonText: '删除',
      cancelButtonText: '取消'
    })
  } catch (e) { return }

  schemes.value = schemes.value.filter(s => s.id !== activeId.value)
  activeId.value = schemes.value.length ? schemes.value[0].id : ''
  persist()
  const g = activeScheme.value ? activeScheme.value.graph : emptyGraph()
  if (canvasApi.loadGraph) canvasApi.loadGraph(g)
  ElMessage.success('方案已删除')
}

function exportScheme() {
  const graph = currentGraph()
  const blob = new Blob([JSON.stringify(graph, null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `${(activeScheme.value && activeScheme.value.name) || 'vision-project'}.json`
  a.click()
  URL.revokeObjectURL(a.href)
}

function importScheme() { projInput.value && projInput.value.click() }

async function onProjectFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const graph = JSON.parse(await f.text())
    if (canvasApi.loadGraph) canvasApi.loadGraph(graph)
    setTimeout(() => saveScheme(false), 400)
    ElMessage.success('方案已导入')
  } catch (err) {
    ElMessage.error('方案文件无效: ' + err.message)
  }
}

/* ---------------- 运行控制 ---------------- */
const running = computed(() => !!(state.source && state.source.playing))
const hasSource = computed(() => !!(state.source && state.source.type && state.source.type !== 'none'))
const nodeCount = computed(() => nodes.value.length)
const frameId = computed(() => Number((state.stats && state.stats.frameId) || 0))
const totalMs = computed(() => Number((state.stats && state.stats.totalMs) || 0))
const sourceLabel = computed(() => {
  const s = state.source || {}
  if (!s.type || s.type === 'none') return '未加载数据源'
  const name = (s.name || '').split(/[\\/]/).pop()
  return `${s.type === 'video' ? '视频' : '图像'} · ${name || '未命名'}`
})

async function toggleRun() {
  if (!hasSource.value) {
    ElMessage.warning('先在画布上添加数据源节点并选择文件')
    return
  }
  try {
    if (state.source.type === 'video') {
      await api.post('/api/source/control', { action: state.source.playing ? 'pause' : 'play' })
    } else {
      await api.post('/api/source/control', { action: 'reprocess' })
      ElMessage.success('已重新运行方案')
    }
    state.source = await api.get('/api/source/state')
  } catch (err) {
    ElMessage.error(err.message)
  }
}

/* ---------------- 预览框选：搜索 ROI / 建模板 ---------------- */
async function onCrop(rect) {
  // 参数面板点「框选 ROI」：框选结果写回该节点的 roiX/Y/W/H（按预览输出尺寸的百分比）
  if (state.cropNodeId) {
    const nodeId = state.cropNodeId
    const n = nodes.value.find(x => x.id === nodeId)
    const W = (state.stats && state.stats.width) || (state.source && state.source.width) || 0
    const H = (state.stats && state.stats.height) || (state.source && state.source.height) || 0
    state.cropNodeId = ''
    state.cropping = false
    if (!n || !W || !H) {
      ElMessage.error('没有可用的预览图像，无法设置 ROI')
      return
    }
    let x = Math.max(0, Math.min(99, Math.round(rect.x / W * 100)))
    let y = Math.max(0, Math.min(99, Math.round(rect.y / H * 100)))
    let w = Math.max(1, Math.round(rect.w / W * 100))
    let h = Math.max(1, Math.round(rect.h / H * 100))
    if (x + w > 100) w = 100 - x
    if (y + h > 100) h = 100 - y
    n.data.onParam({ roiX: x, roiY: y, roiW: w, roiH: h, searchMode: 'roi' })
    ElMessage.success(`搜索 ROI 已更新：X ${x}% Y ${y}% W ${w}% H ${h}%`)
    return
  }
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

// Esc / 取消框选时清掉 ROI 目标节点，避免下一次框选误写
watch(() => state.cropping, (v) => { if (!v) state.cropNodeId = '' })

/* ---------------- 自动生成示例方案 ---------------- */
// 每个示例配一套独立样本图（tools/gen_demo_samples.py 生成，随前端分发并入库）。
// 点击按钮 = 单步触发：上传该例场景图 → 注册该例模板 → 生成完整管线 →
// 作为一个普通（可编辑）方案追加到方案列表并激活。可反复点击生成不同示例。
const DEMO_SCHEMES = [
  { key: 'template',   name: '模板匹配',   op: 'template_match',
    params: { method: 'ccoeff', threshold: 0.6, maxCount: 5, scaleMin: 0.8, scaleMax: 1.2, scaleSteps: 9, draw: true } },
  { key: 'feature',    name: '特征匹配',   op: 'feature_match',
    params: { features: 800, ratio: 0.75, minInliers: 8, draw: true } },
  { key: 'backproject',name: '颜色反投影', op: 'backproject',
    params: { bins: 32, thresh: 60, alpha: 0.45, draw: true } },
  { key: 'shape',      name: '形状匹配',   op: 'shape_match',
    params: { method: 'hu1', limit: 0.5, minArea: 300, maxCount: 20 } },
  { key: 'contour',    sampleKey: 'contour1280center', name: '轮廓匹配',   op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: true, drawCenter: false, drawAngle: true, drawIndex: true } },
  { key: 'contour_align', sampleKey: 'contour1280center', name: '轮廓匹配 + 位置修正', op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: false, drawCenter: false, drawAngle: true, drawIndex: true },
    chain: [{ op: 'pose_align', params: { count: 1, padding: 8, draw: true } }] },
  { key: 'compare',    name: '直方图比较', op: 'compare_hist',
    params: { method: 'corr', bins: 64, threshold: 0.5 } },
  { key: 'psnr',       name: 'PSNR 质量',  op: 'psnr',
    params: { threshold: 25, overlay: true } },
  { key: 'ssim',       name: '结构相似性', op: 'ssim',
    params: { win: 11, threshold: 0.5, heatmap: true, overlay: true } },
  { key: 'hash',       name: '图像哈希',   op: 'img_hash',
    params: { method: 'phash', maxDist: 12 } },
  // 视频示例放在最后：生成耗时较长，选中后显示实时进度。
  { key: 'contour_video', sampleKey: 'contour1280center', backendVideo: true,
    name: '轮廓匹配（运动视频）', op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: true, drawCenter: false, drawAngle: true, drawIndex: true } }
]

const DEFAULT_DEMO = DEMO_SCHEMES.find(d => !d.backendVideo) || DEMO_SCHEMES[0]
let demoLoading = false          // 防重入
const demoDialog = ref(false)    // 选择匹配类型的弹窗
const demoChoice = ref(DEFAULT_DEMO.key)   // 图片示例优先
const schemeOptions = computed(() => schemes.value.map(s => ({ id: s.id, name: s.name })))

// 右侧图标条：每个处理节点一个图标按钮（点击开/关实时悬浮窗）
const nodeRailItems = computed(() => nodes.value
  .filter(n => n.type !== 'source' && n.data && n.data.op)
  .map(n => ({
    id: n.id,
    title: n.data.title || n.data.op,
    icon: iconOf(n.data.op, n.data.category)
  })))
function nodeTip(n) {
  const open = isNodeWindowOpen(n.id)
  return `${n.id} · ${n.title}（点击${open ? '关闭' : '显示'}悬浮窗）`
}

// 视频示例生成进度（后端每帧更新，前端轮询画进度条）
const videoGenDlg = ref(false)
const videoGenPercent = ref(0)
const videoGenStage = ref('准备生成…')
let genPollTimer = null

function scheduleGenPoll() {
  genPollTimer = setTimeout(pollGenProgress, 120)
}
async function pollGenProgress() {
  genPollTimer = null
  if (!videoGenDlg.value) return
  try {
    const p = await api.get('/api/examples/contour-motion/progress')
    if (!videoGenDlg.value) return
    // 忽略上一次生成遗留的 done 快照，避免新一轮刚打开就显示 100%/“生成完成”
    if (!p.done) {
      const pct = Number(p.percent)
      if (Number.isFinite(pct)) videoGenPercent.value = Math.max(videoGenPercent.value, Math.min(99, pct))
      if (p.stage) {
        videoGenStage.value = p.running && p.frameIndex > 0 && p.frameCount
          ? `${p.stage}（${p.frameIndex}/${p.frameCount} 帧）`
          : p.stage
      }
    }
  } catch (e) { /* 生成结束/连接切换时忽略，继续轮询直到 POST 返回 */ }
  if (videoGenDlg.value) scheduleGenPoll()
}
function startVideoGenProgress() {
  videoGenPercent.value = 0
  videoGenStage.value = '准备生成…'
  videoGenDlg.value = true
  clearTimeout(genPollTimer)
  genPollTimer = setTimeout(pollGenProgress, 120)
}
function finishVideoGenProgress(ok) {
  clearTimeout(genPollTimer)
  genPollTimer = null
  if (ok) {
    videoGenPercent.value = 100
    videoGenStage.value = '生成完成，正在加载视频…'
    setTimeout(() => { videoGenDlg.value = false }, 500)
  } else {
    videoGenDlg.value = false
  }
}

function openDemoDialog() {
  demoChoice.value = DEFAULT_DEMO.key
  demoDialog.value = true
}
function confirmDemo() {
  demoDialog.value = false
  generateDemo(demoChoice.value)
}
const selectValue = computed(() => activeId.value)

async function registerSampleTemplate(key) {
  const name = `示例·${key}`
  let tpl = (state.templates || []).find(t => t.name === name)
  if (!tpl) {
    const buf = await fetch(`/samples/ex-${key}-mark.png`).then(r => {
      if (!r.ok) throw new Error(`模板图缺失: ${key}`)
      return r.arrayBuffer()
    })
    const res = await api.upload(
      `/api/templates?name=${encodeURIComponent(name)}&group=${encodeURIComponent('内置示例')}`,
      buf
    )
    tpl = { id: res.id, name }
    await refreshTemplates()
  }
  return tpl
}

async function generateDemo(key) {
  if (demoLoading) return
  demoLoading = true
  const d = DEMO_SCHEMES.find(x => x.key === key) || DEMO_SCHEMES[0]
  const isVideoDemo = !!d.backendVideo
  if (isVideoDemo) startVideoGenProgress()
  try {
    const sampleKey = d.sampleKey || d.key
    let sourceName = ''
    let videoAsset = ''
    if (d.backendVideo) {
      // 由后端实时绘制 100 帧并编码 MP4；模板也由同一次绘制生成，
      // 不依赖预生成视频、Python 或静态示例模板。
      const st = await api.post('/api/examples/contour-motion', {})
      sourceName = st.videoName || 'contour_motion_demo.mp4'
      videoAsset = st.asset || ''
      videoGenPercent.value = Math.max(videoGenPercent.value, 98)
      videoGenStage.value = '视频已生成，正在加载…'
      await refreshTemplates()
    } else {
      const scene = `/samples/ex-${sampleKey}-scene.png`
      const blob = await fetch(scene).then(r => {
        if (!r.ok) throw new Error(`场景图缺失: ${sampleKey}`)
        return r.blob()
      })
      await api.upload('/api/source/upload?name=' + scene.split('/').pop(), blob)
      sourceName = scene.split('/').pop()
    }
    const tpl = videoAsset
      ? { id: videoAsset, name: '示例·运动视频轮廓' }
      : await registerSampleTemplate(sampleKey)
    await loadSource()

    // 管线：数据源 → 灰度 → 匹配算子（→ 可选后续算子，如位置修正）。
    // y 按各节点 handle 垂直中心对齐，连线近乎水平。
    // 边显式带 type: 'bezier'，与画布默认曲线样式一致。
    const nodes = [
      { id: 's1', type: 'source', name: sourceName, position: { x: 60, y: 268 } },
      { id: 'n1', op: 'gray', params: {}, position: { x: 430, y: 300 } },
      { id: 'n2', op: d.op, params: { ...d.params, asset: tpl.id }, position: { x: 800, y: 210 } }
    ]
    const edges = [
      { source: 's1', target: 'n1', type: 'default' },
      { source: 'n1', target: 'n2', type: 'default' }
    ]
    let prev = 'n2'
    ;(d.chain || []).forEach((step, i) => {
      const id = `n${i + 3}`
      nodes.push({
        id, op: step.op, params: { ...(step.params || {}) },
        position: { x: 800 + (i + 1) * 300, y: 210 }
      })
      edges.push({ source: prev, target: id, type: 'default' })
      prev = id
    })
    const graph = { nodes, edges }

    // 先把当前画布存回旧方案，再把新示例作为普通方案追加并激活（可自由编辑）
    saveScheme(true)
    const name = `${d.name}示例 ${schemes.value.filter(s => s.name.startsWith(d.name)).length + 1}`
    const s = { id: newId(), name, graph, builtin: true, updatedAt: Date.now() }
    schemes.value.push(s)
    activeId.value = s.id
    persist()
    canvasApi.loadGraph(graph)
    ElMessage.success(`已生成「${name}」，可自由编辑`)
    if (isVideoDemo) finishVideoGenProgress(true)
  } catch (err) {
    if (isVideoDemo) finishVideoGenProgress(false)
    ElMessage.error('示例生成失败: ' + err.message)
  } finally {
    demoLoading = false
  }
}

function onSchemeSelect(id) { switchScheme(id) }

/* ---------------- 初始化 ---------------- */
async function loadSource() {
  try { state.source = await api.get('/api/source/state') } catch (e) { /* 静默 */ }
}

watch(pinnedRight, (v) => localStorage.setItem('vn.previewPin', v ? '1' : '0'))

// 画布变动后自动存回当前方案，避免刷新 / 重启丢节点
let autoSaveTimer = null
function scheduleAutoSave() {
  if (autoSaveTimer) clearTimeout(autoSaveTimer)
  autoSaveTimer = setTimeout(() => {
    if (canvasApi.toGraph) saveScheme(true)
  }, 900)
}

// 「框选建模板」时自动把右侧预览面板固定展开，否则用户看不到可框选区域
watch(() => state.previewRequest, () => { pinnedRight.value = true })

onMounted(async () => {
  if (window.vnWin && window.vnWin.onState) window.vnWin.onState(v => { maximized.value = v })
  // 各步骤独立容错：某一步失败（如后端短暂未就绪）不再中断后续步骤，
  // 画布/模板/数据源尽可能加载；失败项给出明确提示
  try {
    state.operators = await api.get('/api/operators')
    console.log('[init] operators loaded:', state.operators.length)
  } catch (err) {
    // 启动竞态偶发失败时自动重试一次，避免算子库永远卡在"正在加载"
    console.error('[init] operators FAILED:', err && (err.name + ': ' + err.message))
    ElMessage.error('算子清单加载失败: ' + err.message)
    setTimeout(() => {
      api.get('/api/operators')
        .then((d) => { state.operators = d; console.log('[init] operators retry ok:', d.length) })
        .catch((e) => console.error('[init] operators retry FAILED:', e && (e.name + ': ' + e.message)))
    }, 3000)
  }
  try {
    await refreshTemplates()
  } catch (err) {
    ElMessage.error('模板库加载失败: ' + err.message)
  }
  try {
    await loadSource()
  } catch (err) {
    ElMessage.error('数据源状态加载失败: ' + err.message)
  }
  try {
    if (activeScheme.value) {
      if (canvasApi.loadGraph) canvasApi.loadGraph(activeScheme.value.graph)
    } else {
      const graph = await api.get('/api/pipeline')
      if (canvasApi.loadGraph) canvasApi.loadGraph(graph)
      // 首次使用：把后端当前图落成一个默认方案，避免顶栏显示"未命名"
      setTimeout(() => { if (!activeScheme.value) saveScheme(true) }, 600)
    }
  } catch (err) {
    ElMessage.error('方案加载失败: ' + err.message)
  }
  pollTimer = setInterval(loadSource, 800)
  canvasApi.onGraphChange = scheduleAutoSave
})

onBeforeUnmount(() => {
  if (pollTimer) clearInterval(pollTimer)
  if (autoSaveTimer) clearTimeout(autoSaveTimer)
})
</script>

<template>
  <div class="app">
    <header class="topbar" @dblclick.self="winMax">
      <div class="brand">
        <span class="logo">◈</span>
        <span class="name">Vision Node</span>
        <span class="ver">v0.3</span>
      </div>
      <span class="tb-sep"></span>

      <div class="scheme-bar">
        <el-tooltip content="选择一个匹配类型，自动生成示例方案（可编辑、不可删除）" placement="bottom" :show-after="400">
          <el-button size="small" type="primary" plain :icon="Aim" :loading="demoLoading" @click="openDemoDialog">
            生成示例
          </el-button>
        </el-tooltip>
        <el-select
          :model-value="selectValue"
          class="scheme-sel"
          size="small"
          :placeholder="schemeOptions.length ? '选择方案' : '无'"
          @change="onSchemeSelect"
        >
          <el-option v-for="s in schemeOptions" :key="s.id" :label="s.name" :value="s.id" />
        </el-select>
        <el-button size="small" :icon="Plus" @click="createScheme">新建</el-button>
        <el-button size="small" :icon="Check" @click="saveScheme(false)">保存</el-button>
        <el-tooltip content="删除当前方案（内置示例删除后可重新生成）" placement="bottom" :show-after="400">
          <el-button size="small" :icon="Delete" @click="removeScheme">删除</el-button>
        </el-tooltip>
        <el-tooltip content="导出方案 JSON" placement="bottom" :show-after="400">
          <el-button size="small" :icon="Download" circle @click="exportScheme" />
        </el-tooltip>
        <el-tooltip content="导入方案 JSON" placement="bottom" :show-after="400">
          <el-button size="small" :icon="Upload" circle @click="importScheme" />
        </el-tooltip>
        <input ref="projInput" type="file" accept=".json" style="display:none" @change="onProjectFile" />
      </div>
      <span class="tb-sep"></span>

      <el-button
        class="run-btn"
        size="small"
        :type="running ? 'warning' : 'success'"
        :icon="running ? VideoPause : VideoPlay"
        @click="toggleRun"
      >{{ running ? '暂停' : '运行' }}</el-button>

      <span class="tb-sep tb-sep-right"></span>
      <div class="spacer"></div>

      <el-tooltip content="相机几何（标定 / 位姿 / 立体）" placement="bottom" :show-after="400">
        <el-button class="geo-entry" size="small" :icon="Aim" circle @click="showGeom = true" />
      </el-tooltip>
      <el-tooltip content="系统设置与诊断" placement="bottom" :show-after="400">
        <el-button class="sys-entry" size="small" :icon="Setting" circle @click="showSystem = true" />
      </el-tooltip>

      <span class="conn"><i :class="{ ok: state.connected }"></i>{{ state.connected ? '已连接' : '未连接' }}</span>

      <div class="win-ctrl">
        <el-tooltip content="最小化" placement="bottom" :show-after="400">
          <button class="wbtn" @click="winMin">–</button>
        </el-tooltip>
        <el-tooltip :content="maximized ? '还原' : '最大化'" placement="bottom" :show-after="400">
          <button class="wbtn" @click="winMax">{{ maximized ? '❐' : '□' }}</button>
        </el-tooltip>
        <el-tooltip content="关闭" placement="bottom" :show-after="400">
          <button class="wbtn close" @click="winClose">✕</button>
        </el-tooltip>
      </div>
    </header>

    <div class="body">
      <OpPalette />
      <FlowCanvas />
      <aside class="right" :class="{ pinned: pinnedRight }">
        <div class="rail">
          <el-tooltip :content="pinnedRight ? '取消固定（恢复悬浮展开）' : '固定预览与参数面板'" placement="left" :show-after="260" :offset="10">
            <button
              class="rail-btn"
              :class="{ active: pinnedRight }"
              @click="pinnedRight = !pinnedRight"
            >
              <el-icon><Picture /></el-icon>
            </button>
          </el-tooltip>
          <div v-if="nodeRailItems.length" class="rail-sep"></div>
          <div v-if="nodeRailItems.length" class="rail-nodes">
            <el-tooltip
              v-for="n in nodeRailItems"
              :key="n.id"
              :content="nodeTip(n)"
              placement="left"
              :show-after="260"
              :offset="10"
            >
              <button
                class="rail-btn rail-node-btn"
                :class="{ active: isNodeWindowOpen(n.id) }"
                @click="toggleNodeWindow(n.id)"
              >
                <el-icon><component :is="n.icon" /></el-icon>
                <i v-if="isNodeWindowOpen(n.id)" class="rail-node-dot"></i>
              </button>
            </el-tooltip>
          </div>
        </div>
        <div class="panel">
          <PreviewPanel @crop="onCrop">
            <template #tools>
              <el-tooltip :content="pinnedRight ? '点击切换为悬浮显示' : '点击切换为固定显示'" placement="bottom" :show-after="300">
                <button
                  class="pin-toggle"
                  :class="{ on: pinnedRight }"
                  @click="pinnedRight = !pinnedRight"
                >
                  <el-icon><StarFilled v-if="pinnedRight" /><Star v-else /></el-icon>
                  {{ pinnedRight ? '固定' : '悬浮' }}
                </button>
              </el-tooltip>
            </template>
          </PreviewPanel>
          <ParamPanel />
        </div>
      </aside>
    </div>

    <VideoBar />

    <footer class="statusbar">
      <div class="sb-group">
        <span class="sb-dot" :class="{ ok: state.connected }"></span>
        <span class="sb-item">{{ state.connected ? '在线' : '离线' }}</span>
        <span class="sb-sep"></span>
        <span class="sb-item">{{ sourceLabel }}</span>
        <span v-if="state.source && state.source.width" class="sb-sep"></span>
        <span v-if="state.source && state.source.width" class="sb-item">
          {{ state.source.width }}×{{ state.source.height }}
        </span>
        <span v-if="state.source && state.source.type === 'video'" class="sb-item">
          {{ Math.round(state.source.fps || 0) }} fps
        </span>
      </div>
      <div class="sb-group sb-center">
        <span class="sb-item">方案 · {{ activeScheme ? activeScheme.name : '未命名' }}</span>
        <span class="sb-sep"></span>
        <span class="sb-item">{{ nodeCount }} 个节点</span>
        <span v-if="frameId" class="sb-sep"></span>
        <span v-if="frameId" class="sb-item">帧 {{ frameId }}</span>
      </div>
      <div class="sb-group sb-right">
        <span class="sb-item">处理耗时 {{ totalMs.toFixed(1) }} ms</span>
        <span class="sb-sep"></span>
        <span class="sb-item">Vision Node v0.3</span>
      </div>
    </footer>

    <el-dialog v-model="demoDialog" title="选择匹配类型" width="520px" align-center>
      <p class="demo-tip">图片示例优先展示；选择视频示例后，后端会实时绘制并编码 MP4，生成过程显示进度条。方案和模板都可自由编辑或删除，删除后再次生成即可恢复。</p>
      <el-radio-group v-model="demoChoice" class="demo-grid">
        <template v-for="d in DEMO_SCHEMES" :key="d.key">
          <div v-if="d.backendVideo" class="demo-divider">
            视频示例 <span>生成约 4 秒 · 显示实时进度</span>
          </div>
          <el-radio :value="d.key" border>
            <span class="demo-name">{{ d.name }}</span>
            <code>{{ d.op }}</code>
          </el-radio>
        </template>
      </el-radio-group>
      <template #footer>
        <el-button @click="demoDialog = false">取消</el-button>
        <el-button type="primary" :loading="demoLoading" @click="confirmDemo">生成</el-button>
      </template>
    </el-dialog>

    <el-dialog
      v-model="videoGenDlg"
      title="正在生成运动视频"
      width="420px"
      align-center
      :close-on-click-modal="false"
      :close-on-press-escape="false"
      :show-close="false"
    >
      <div class="gen-progress">
        <el-progress
          :percentage="videoGenPercent"
          :stroke-width="10"
          :status="videoGenPercent >= 100 ? 'success' : undefined"
        />
        <p class="gen-stage">{{ videoGenStage }}</p>
        <p class="gen-hint">后端正在实时绘制 20 个目标 × 100 帧，并编码为 10fps MP4；同时生成同源匹配模板。</p>
      </div>
    </el-dialog>

    <SystemPanel v-model="showSystem" />
    <GeometryPanel v-model="showGeom" />

    <NodeFloatWindow
      v-for="(id, i) in nodeWindows"
      :key="id"
      :node-id="id"
      :index="i"
    />
  </div>
</template>
