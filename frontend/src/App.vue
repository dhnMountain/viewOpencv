<script setup>
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Check, Delete, Download, Upload, VideoPlay, VideoPause, Picture, Star, StarFilled, Setting, Aim, Lock } from '@element-plus/icons-vue'
import OpPalette from './components/OpPalette.vue'
import FlowCanvas from './components/FlowCanvas.vue'
import PreviewPanel from './components/PreviewPanel.vue'
import ParamPanel from './components/ParamPanel.vue'
import SystemPanel from './components/SystemPanel.vue'
import GeometryPanel from './components/GeometryPanel.vue'
import VideoBar from './components/VideoBar.vue'
import { api } from './api'
import { state, canvasApi, refreshTemplates } from './store'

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
  if (demoMode.value || state.locked) return   // 默认演示方案只读，不落盘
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

/* ---------------- 预览框选建模板 ---------------- */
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

/* ---------------- 默认演示方案 ---------------- */
// 每个匹配算子一个内置示例（只读）。样本图随前端构建分发（public/samples/），
// 加载时自动上传为数据源并按名字幂等注册内置模板。
// useScene: true 用场景图（演示"在画面中找目标"），false 用模板图本身
// （演示"标准图 vs 待测图"的质量比对，必然命中）。
const DEMO_SCHEMES = [
  { id: 'demo-template',   name: '模板匹配示例',   op: 'template_match', useScene: true,
    params: { method: 'ccoeff', threshold: 0.6, maxCount: 5, scaleMin: 0.8, scaleMax: 1.2, scaleSteps: 9, draw: true } },
  { id: 'demo-feature',    name: '特征匹配示例',   op: 'feature_match',  useScene: true,
    params: { features: 800, ratio: 0.75, minInliers: 8, draw: true } },
  { id: 'demo-backproject',name: '颜色反投影示例', op: 'backproject',    useScene: true,
    params: { bins: 32, thresh: 60, alpha: 0.45, draw: true } },
  { id: 'demo-shape',      name: '形状匹配示例',   op: 'shape_match',    useScene: true,
    params: { method: 'hu1', limit: 0.5, minArea: 300, maxCount: 20 } },
  { id: 'demo-compare',    name: '直方图比较示例', op: 'compare_hist',   useScene: false,
    params: { method: 'corr', bins: 64, threshold: 0.5 } },
  { id: 'demo-psnr',       name: 'PSNR 示例',      op: 'psnr',           useScene: false,
    params: { threshold: 25, overlay: true } },
  { id: 'demo-ssim',       name: '结构相似性示例', op: 'ssim',           useScene: false,
    params: { win: 11, threshold: 0.5, heatmap: true, overlay: true } },
  { id: 'demo-hash',       name: '图像哈希示例',   op: 'img_hash',       useScene: false,
    params: { method: 'phash', maxDist: 12 } }
]

const demoMode = ref(false)
const demoSchemeId = ref(DEMO_SCHEMES[0].id)
let demoLoading = false   // 防重入：加载中再点开关/下拉不会并发触发两次 loadDemo

// 下拉内容随模式切换：默认模式列出 8 个内置示例，自定义模式列出用户方案
const schemeOptions = computed(() =>
  demoMode.value
    ? DEMO_SCHEMES.map(d => ({ id: d.id, name: d.name }))
    : schemes.value.map(s => ({ id: s.id, name: s.name }))
)
const selectValue = computed(() =>
  demoMode.value ? demoSchemeId.value : activeId.value
)

async function ensureBuiltinTemplate() {
  let mark = (state.templates || []).find(t => t.name === '内置示例模板')
  if (!mark) {
    const buf = await fetch('/samples/sample-mark.png').then(r => r.arrayBuffer())
    const res = await api.upload(
      `/api/templates?name=${encodeURIComponent('内置示例模板')}&group=${encodeURIComponent('内置')}`,
      buf
    )
    mark = { id: res.id, name: '内置示例模板' }
  }
  return mark
}

async function loadDemo(demoId) {
  if (demoLoading) return
  demoLoading = true
  const d = DEMO_SCHEMES.find(x => x.id === demoId) || DEMO_SCHEMES[0]
  state.locked = true
  try {
    // 数据源：定位类用场景图（找目标），质量类用模板图本身（标准 vs 待测，必然命中）
    const sample = d.useScene ? '/samples/sample-scene.png' : '/samples/sample-mark.png'
    const blob = await fetch(sample).then(r => {
      if (!r.ok) throw new Error('样本图缺失')
      return r.blob()
    })
    await api.upload('/api/source/upload?name=' + sample.split('/').pop(), blob)

    const mark = await ensureBuiltinTemplate()

    // 演示管线：数据源 → 灰度 → 对应匹配算子。
    // y 坐标按各节点高度对齐 handle（handle 都在节点垂直中心），连线近乎水平不绕行
    const params = { ...d.params, asset: mark.id }
    canvasApi.loadGraph({
      nodes: [
        { id: 's1', type: 'source', name: sample.split('/').pop(), position: { x: 60, y: 268 } },
        { id: 'n1', op: 'gray', params: {}, position: { x: 430, y: 300 } },
        { id: 'n2', op: d.op, params, position: { x: 800, y: 210 } }
      ],
      edges: [
        { source: 's1', target: 'n1' },
        { source: 'n1', target: 'n2' }
      ]
    })
    // loadGraph 内部在 nextTick 灌边后会自动 setTimeout(syncNow, 260)，
    // 这里绝不能抢跑同步——边还没进 store 时 PUT 会得到空图并报"节点未连接"
    ElMessage.success(`已加载${d.name}（只读）`)
  } catch (err) {
    ElMessage.error('默认方案加载失败: ' + err.message)
    demoMode.value = false
    state.locked = false
  } finally {
    demoLoading = false
  }
}

function onModeChange(v) {
  if (v) {
    demoSchemeId.value = DEMO_SCHEMES[0].id
    loadDemo(demoSchemeId.value)
  } else {
    state.locked = false
    // loadGraph 内部会自动延时同步，这里只负责切回内容
    canvasApi.loadGraph((activeScheme.value && activeScheme.value.graph) || { nodes: [], edges: [] })
    ElMessage.success('已切回自定义方案')
  }
}

function onSchemeSelect(id) {
  if (demoMode.value) {
    if (id !== demoSchemeId.value) {
      demoSchemeId.value = id
      loadDemo(id)
    }
  } else {
    switchScheme(id)
  }
}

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

      <div class="scheme-bar">
        <el-tooltip content="默认方案为内置演示（样本图+模板匹配，只读）；自定义方案可自由编辑" placement="bottom" :show-after="400">
          <div class="mode-switch">
            <el-icon class="mode-ico"><Lock /></el-icon>
            <span class="mode-label">{{ demoMode ? '默认方案' : '自定义方案' }}</span>
            <el-switch
              v-model="demoMode"
              size="small"
              style="--el-switch-on-color: #4a9eff"
              @change="onModeChange"
            />
          </div>
        </el-tooltip>
        <el-select
          :model-value="selectValue"
          class="scheme-sel"
          size="small"
          placeholder="未命名方案"
          @change="onSchemeSelect"
        >
          <el-option v-for="s in schemeOptions" :key="s.id" :label="s.name" :value="s.id" />
        </el-select>
        <el-button size="small" :icon="Plus" :disabled="demoMode" @click="createScheme">新建</el-button>
        <el-button size="small" :icon="Check" :disabled="demoMode" @click="saveScheme(false)">保存</el-button>
        <el-button size="small" :icon="Delete" :disabled="demoMode" @click="removeScheme">删除</el-button>
        <el-tooltip content="导出方案 JSON" placement="bottom" :show-after="400">
          <el-button size="small" :icon="Download" circle :disabled="demoMode" @click="exportScheme" />
        </el-tooltip>
        <el-tooltip content="导入方案 JSON" placement="bottom" :show-after="400">
          <el-button size="small" :icon="Upload" circle :disabled="demoMode" @click="importScheme" />
        </el-tooltip>
        <input ref="projInput" type="file" accept=".json" style="display:none" @change="onProjectFile" />
      </div>

      <el-button
        size="small"
        :type="running ? 'warning' : 'success'"
        :icon="running ? VideoPause : VideoPlay"
        @click="toggleRun"
      >{{ running ? '暂停' : '运行' }}</el-button>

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
    <SystemPanel v-model="showSystem" />
    <GeometryPanel v-model="showGeom" />
  </div>
</template>
