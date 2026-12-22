<script setup>
import { computed, nextTick, onMounted, onBeforeUnmount, ref, watch } from 'vue'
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
import DatasetWorkspace from './components/DatasetWorkspace.vue'
import { api } from './api'
import { iconOf } from './opIcons'
import {
  state, nodes, canvasApi, refreshTemplates, refreshSources, nodeWindows,
  isNodeWindowOpen, toggleNodeWindow
} from './store'

const projInput = ref(null)
const maximized = ref(false)
const workspaceMode = ref('flow')   // flow = 流程方案；dataset = 标注训练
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

/* ---------------- 项目导出：方案 + 引用资产 + 轮廓模型 ---------------- */
const PROJECT_ASSET_KEYS = ['asset', 'mask', 'reference', 'roiMask', 'template']

function addAssetRefs(set, v) {
  if (Array.isArray(v)) {
    for (const x of v) addAssetRefs(set, x)
  } else if (typeof v === 'string') {
    v.split(',').map(s => s.trim()).filter(Boolean).forEach(x => set.add(x))
  }
}
function collectProjectRefs(graph) {
  const assetIds = new Set()
  const modelIds = new Set()
  for (const n of graph.nodes || []) {
    const p = n.params || {}
    for (const k of PROJECT_ASSET_KEYS) addAssetRefs(assetIds, p[k])
    addAssetRefs(assetIds, p.assets)
    if (typeof p.model === 'string' && p.model.trim()) modelIds.add(p.model.trim())
  }
  return { assetIds: [...assetIds], modelIds: [...modelIds] }
}
function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader()
    r.onload = () => {
      const s = String(r.result || '')
      resolve(s.includes(',') ? s.slice(s.indexOf(',') + 1) : s)
    }
    r.onerror = () => reject(r.error || new Error('读取失败'))
    r.readAsDataURL(blob)
  })
}
function base64ToBlob(b64, type = 'image/png') {
  const bin = atob(b64)
  const arr = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; ++i) arr[i] = bin.charCodeAt(i)
  return new Blob([arr], { type })
}
async function buildProjectBundle(graph) {
  const { assetIds, modelIds } = collectProjectRefs(graph)
  let templates = []
  try { templates = await api.get('/api/templates') } catch (e) { /* 无资产列表时仍导出图 */ }
  const metaById = new Map(templates.map(t => [t.id, t]))
  const assets = []
  for (const id of assetIds) {
    try {
      const resp = await fetch(`/api/templates/${encodeURIComponent(id)}/image`, { cache: 'no-store' })
      if (!resp.ok) continue
      const meta = metaById.get(id) || {}
      assets.push({
        id,
        name: meta.name || id,
        group: meta.group || '导入方案',
        kind: meta.kind || 'template',
        width: meta.width,
        height: meta.height,
        image: await blobToBase64(await resp.blob())
      })
    } catch (e) { /* 单个资产失败不阻塞导出 */ }
  }
  const models = []
  for (const id of modelIds) {
    try {
      models.push(await api.get(`/api/contour/models/${encodeURIComponent(id)}`))
    } catch (e) { /* 模型缺失则跳过 */ }
  }
  return {
    format: 'vision-node-project',
    version: 2,
    exportedAt: new Date().toISOString(),
    graph,
    assets,
    models
  }
}
async function restoreProjectBundle(bundle) {
  const assetMap = {}
  const modelMap = {}
  for (const a of bundle.assets || []) {
    if (!a || !a.image) continue
    try {
      const q = new URLSearchParams({
        name: a.name || a.id || '导入资产',
        group: a.group || '导入方案',
        kind: a.kind || 'template'
      })
      const res = await api.upload(`/api/templates?${q}`, base64ToBlob(a.image, 'image/png'))
      if (res && res.id) assetMap[a.id] = res.id
    } catch (e) { /* 资产导入失败时保留旧 id */ }
  }
  for (const m of bundle.models || []) {
    if (!m || !m.levels) continue
    const copy = JSON.parse(JSON.stringify(m))
    const oldId = copy.id
    if (copy.assetId && assetMap[copy.assetId]) copy.assetId = assetMap[copy.assetId]
    if (copy.maskId && assetMap[copy.maskId]) copy.maskId = assetMap[copy.maskId]
    try {
      const res = await api.post('/api/contour/models/import', copy)
      if (res && res.id && oldId) modelMap[oldId] = res.id
    } catch (e) { /* 单个模型失败不阻塞方案 */ }
  }
  const graph = bundle.graph || { nodes: [], edges: [] }
  const remapAssetStr = v => {
    const arr = Array.isArray(v) ? v : String(v || '').split(',').map(s => s.trim()).filter(Boolean)
    return arr.map(x => assetMap[x] || x).join(',')
  }
  for (const n of graph.nodes || []) {
    const p = n.params
    if (!p) continue
    for (const k of PROJECT_ASSET_KEYS) {
      if (p[k] && assetMap[p[k]]) p[k] = assetMap[p[k]]
    }
    if (p.assets) p.assets = remapAssetStr(p.assets)
    if (p.model && modelMap[p.model]) p.model = modelMap[p.model]
  }
  await refreshTemplates()
  window.dispatchEvent(new Event('vn:models-changed'))
  return graph
}

async function exportScheme() {
  try {
    const bundle = await buildProjectBundle(currentGraph())
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${(activeScheme.value && activeScheme.value.name) || 'vision-project'}.vision.json`
    a.click()
    URL.revokeObjectURL(a.href)
    ElMessage.success(`已导出方案：${bundle.assets.length} 个资产、${bundle.models.length} 个模型`)
  } catch (e) {
    ElMessage.error('方案导出失败: ' + e.message)
  }
}

function importScheme() { projInput.value && projInput.value.click() }

async function onProjectFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const data = JSON.parse(await f.text())
    let graph = data
    if (data && data.format === 'vision-node-project') {
      graph = await restoreProjectBundle(data)
      ElMessage.success(`方案已导入：${(data.assets || []).length} 个资产、${(data.models || []).length} 个模型`)
    } else {
      ElMessage.success('方案已导入')
    }
    if (canvasApi.loadGraph) canvasApi.loadGraph(graph)
    setTimeout(() => saveScheme(false), 400)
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

/* ---------------- 预览框选：图形搜索区 / 建模板 ---------------- */
async function onCrop(c) {
  // 参数面板的 ROI 菜单：矩形沿用百分比快速路径；圆形/多边形写 roiShapes（归一化坐标）
  if (state.cropNodeId) {
    const nodeId = state.cropNodeId
    const n = nodes.value.find(x => x.id === nodeId)
    const W = (state.stats && state.stats.width) || (state.source && state.source.width) || 0
    const H = (state.stats && state.stats.height) || (state.source && state.source.height) || 0
    state.cropNodeId = ''
    state.cropping = false
    state.cropMode = ''
    if (!n || !W || !H) {
      ElMessage.error('没有可用的预览图像，无法设置搜索区')
      return
    }
    const mode = c.mode || 'roi-rect'
    const norm = v => Math.max(0, Math.min(1, v))
    const isContour = ['contour_match', 'fast_match', 'high_precision_match'].includes(n.data.op)
    if (!isContour) {
      if (mode !== 'roi-rect' && mode !== 'mask-rect') {
        ElMessage.info('测量工具目前支持矩形 ROI/屏蔽区；圆形/多边形请用轮廓匹配的搜索区')
        return
      }
      let shapes = []
      try { shapes = JSON.parse(n.data.params.rois || '[]') } catch (e) { shapes = [] }
      if (!Array.isArray(shapes)) shapes = []
      const exclude = mode === 'mask-rect'
      shapes.push({
        type: 'rect',
        exclude,
        x: norm(c.x / W), y: norm(c.y / H),
        w: norm(c.w / W), h: norm(c.h / H)
      })
      n.data.onParam({ rois: JSON.stringify(shapes) })
      const nRoi = shapes.filter(s => !s.exclude).length
      const nMask = shapes.filter(s => s.exclude).length
      ElMessage.success(`已添加${exclude ? '屏蔽区' : '矩形 ROI'}：${nRoi} 个 ROI / ${nMask} 个屏蔽区`)
      return
    }
    if (mode === 'roi-rect') {
      let x = Math.max(0, Math.min(99, Math.round(c.x / W * 100)))
      let y = Math.max(0, Math.min(99, Math.round(c.y / H * 100)))
      let w = Math.max(1, Math.round(c.w / W * 100))
      let h = Math.max(1, Math.round(c.h / H * 100))
      if (x + w > 100) w = 100 - x
      if (y + h > 100) h = 100 - y
      n.data.onParam({ roiX: x, roiY: y, roiW: w, roiH: h, roiShapes: '', searchMode: 'roi' })
      ElMessage.success(`矩形搜索区：X ${x}% Y ${y}% W ${w}% H ${h}%`)
      return
    }
    let shapes = []
    try { shapes = JSON.parse(n.data.params.roiShapes || '[]') } catch (e) { shapes = [] }
    if (mode === 'roi-circle') {
      shapes.push({
        type: 'circle',
        cx: norm(c.cx / W),
        cy: norm(c.cy / H),
        r: norm(c.r / Math.max(1, Math.min(W, H)))
      })
    } else if (mode === 'roi-polygon') {
      const points = (c.points || []).map(p => [norm(p.x / W), norm(p.y / H)])
      if (points.length < 3) return
      shapes.push({ type: 'polygon', points })
    }
    n.data.onParam({ roiShapes: JSON.stringify(shapes), searchMode: 'roi' })
    ElMessage.success(`搜索区已添加，共 ${shapes.length} 个图形`)
    return
  }
  try {
    const { value } = await ElMessageBox.prompt('给模板起个名字', '从框选创建模板', {
      confirmButtonText: '创建',
      cancelButtonText: '取消',
      inputValue: `模板${state.templates.length + 1}`
    })
    await api.post('/api/templates/crop', {
      name: value || '模板', group: '默认',
      x: c.x, y: c.y, w: c.w, h: c.h
    })
    await refreshTemplates()
    state.cropping = false
    state.cropMode = ''
    ElMessage.success('模板已创建，可从左侧样本库拖入画布')
  } catch (err) {
    state.cropping = false
    state.cropMode = ''
    if (err !== 'cancel' && err && err.message) ElMessage.error(err.message)
  }
}

// Esc / 取消框选时清掉 ROI 目标节点，避免下一次框选误写
watch(() => state.cropping, (v) => {
  if (!v) { state.cropNodeId = ''; state.cropMode = '' }
})

/* ---------------- 自动生成示例方案 ---------------- */
// 每个示例配一套独立样本图（tools/gen_demo_samples.py 生成，随前端分发并入库）。
// 点击按钮 = 单步触发：上传该例场景图 → 注册该例模板 → 生成完整管线 →
// 作为一个普通（可编辑）方案追加到方案列表并激活。可反复点击生成不同示例。
const colorAreaJudge = (source = 'n2') => ({
  op: 'condition',
  params: { source, field: 'areaMM2', op: 'between', low: 27, high: 30, draw: true }
})

// 颜色有无示例：同一张多色场景上，用不同 ROI + HSV 范围分别检测六种颜色。
const colorPresenceDemo = (key, name, roi, hsv, sampleKey = 'colorpresence-multi') => ({
  key, sampleKey, noGray: true, noTemplate: true,
  name, op: 'color_presence',
  params: { ...roi, ...hsv, ratioMin: 3.0, openSize: 0, draw: true },
  chain: [{ op: 'condition', params: { source: 'n2', field: 'present',
            op: 'equals', low: 1, draw: true } }]
})

// 五种 YOLO 训练类型元数据：示例弹窗、示例生成提示与方案命名共用，确保每个示例都标清对应训练类型。
const TRAIN_TASK_ORDER = ['detect', 'classify', 'segment', 'pose', 'obb']
const TRAIN_TASK_META = {
  detect:   { label: '目标检测',   tag: '检测',   dataset: '示例·表面缺陷',   modelName: '示例·表面缺陷 v1',
              tip: '矩形框标注 · 定位 / 计数 / 缺陷' },
  classify: { label: '整图分类',   tag: '分类',   dataset: '示例·外观分类',   modelName: '示例·外观分类 v1',
              tip: '整图选类别 · 正反面 / OK-NG' },
  segment:  { label: '实例分割',   tag: '分割',   dataset: '示例·缺陷分割',   modelName: '示例·缺陷分割 v1',
              tip: '多边形标注 · 掩膜面积占比' },
  pose:     { label: '姿态关键点', tag: '姿态',   dataset: '示例·机构姿态',   modelName: '示例·机构姿态 v1',
              tip: '框 + 关键点 · 角度 / 位姿' },
  obb:      { label: '旋转框 OBB', tag: '旋转框', dataset: '示例·旋转框定位', modelName: '示例·旋转框定位 v1',
              tip: '带角度旋转框 · 斜放工件定位' }
}
function taskMeta(task) { return TRAIN_TASK_META[task] || TRAIN_TASK_META.detect }

const DEMO_SCHEMES = [
  { key: 'template',   name: '模板匹配',   op: 'template_match',
    params: { method: 'ccoeff', threshold: 0.6, maxCount: 5, scaleMin: 0.8, scaleMax: 1.2, scaleSteps: 9, draw: true } },
  { key: 'feature',    sampleKey: 'featurebadge', name: '特征匹配', op: 'feature_match',
    params: { matchMode: 'precise', minScore: 0.5, maxCount: 5, overlap: 80,
              angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.5, scaleMax: 1.5, scaleSteps: 6,
              roiX: 0, roiY: 0, roiW: 100, roiH: 100, searchMode: 'roi',
              expectedCount: 3, polarity: 'ignore', contrast: 30, feature: 1,
              thresholdMode: 'manual', speed: 4, sort: 'score', subpixel: true,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 3, judgeHigh: 3,
              draw: true, drawPoints: true, drawCenter: false,
              drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 3, draw: true } }] },
  { key: 'target_locate', sampleKey: 'featurebadge', name: '目标定位', op: 'target_locate',
    params: { matchMode: 'precise', minScore: 0.5, maxCount: 5, overlap: 80,
              angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.5, scaleMax: 1.5, scaleSteps: 6,
              roiX: 0, roiY: 0, roiW: 100, roiH: 100, searchMode: 'roi',
              expectedCount: 3, polarity: 'ignore', contrast: 30, feature: 1,
              thresholdMode: 'manual', speed: 4, sort: 'score', subpixel: true,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 3, judgeHigh: 3,
              draw: true, drawPoints: true, drawCenter: false,
              drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 3, draw: true } }] },
  { key: 'sift',       sampleKey: 'featurebadge', name: 'SIFT 特征匹配', op: 'sift_match',
    params: { features: 1200, ratio: 0.75, minInliers: 6, minScore: 0.25,
              maxCount: 5, overlap: 30, angleMin: -180, angleMax: 180,
              scaleMin: 0.5, scaleMax: 1.5, roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              sort: 'score', expectedCount: 3,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 3, judgeHigh: 3,
              draw: true, drawPoints: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 3, draw: true } }] },
  { key: 'backproject',name: '颜色反投影', op: 'backproject',
    params: { bins: 32, thresh: 60, alpha: 0.45, draw: true } },
  { key: 'shape',      name: '形状匹配',   op: 'shape_match',
    params: { method: 'hu1', minScore: 0.7, limit: 0.5, prep: 'otsu',
              minArea: 800, maxArea: 15000, maxCount: 10, overlap: 30,
              angleMin: -180, angleMax: 180, scaleMin: 0.5, scaleMax: 2.0,
              roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              sort: 'score', expectedCount: 3,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 3, judgeHigh: 3,
              draw: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 3, draw: true } }] },
  { key: 'angle_locate', sampleKey: 'anglelocate', name: '角度定位·直边',
    op: 'angle_locate', noGray: true, noTemplate: true,
    params: { mode: 'single',
              x1Pct: 18.75, y1Pct: 65, x2Pct: 81.25, y2Pct: 32.5,
              caliperCount: 20, caliperLengthPx: 24, caliperWidth: 3, filterSize: 3,
              scanAngle: 0, polarity: 'any', edgeSelect: 'strongest',
              edgeThreshold: 20, minEdgeScore: 0, subpixel: true,
              fitMethod: 'robust', maxResidualPx: 1.5, minInliers: 8,
              outlierReject: true, outputMode: 'lineA', angleRange: 'signed',
              angleOffset: 0, direction: false, originMode: 'lineMidpoint',
              frameW: 0, frameH: 0,
              judgeEnable: true, judgeField: 'angle', judgeOp: 'between',
              judgeLow: -19, judgeHigh: -17, draw: true } },
  { key: 'angle_locate_bisector', sampleKey: 'anglebisector', name: '角度定位·角平分线',
    op: 'angle_locate', noGray: true, noTemplate: true,
    params: { mode: 'two_line',
              x1Pct: 46.875, y1Pct: 69, x2Pct: 21.875, y2Pct: 21,
              x1PctB: 53.125, y1PctB: 69, x2PctB: 78.125, y2PctB: 21,
              caliperCount: 16, caliperLengthPx: 24, caliperWidth: 3, filterSize: 3,
              scanAngle: 0, polarity: 'any', edgeSelect: 'strongest',
              edgeThreshold: 20, minEdgeScore: 0, subpixel: true,
              fitMethod: 'robust', maxResidualPx: 1.5, minInliers: 6,
              outlierReject: true, outputMode: 'bisector', angleRange: 'signed',
              angleOffset: 0, direction: false, originMode: 'intersection',
              frameW: 0, frameH: 0,
              judgeEnable: true, judgeField: 'angle', judgeOp: 'between',
              judgeLow: -91, judgeHigh: -89, draw: true } },
  { key: 'angle_motion', name: '角度定位·旋转直角件', op: 'angle_locate',
    backendVideo: true, videoApi: '/api/examples/angle-motion',
    videoProgressApi: '/api/examples/angle-motion/progress',
    noGray: true, noTemplate: true,
    params: { mode: 'single', searchMode: 'auto',
              autoMinLengthPx: 300, autoHoughThreshold: 100, autoMaxGapPx: 20,
              caliperCount: 24, caliperLengthPx: 40, caliperWidth: 3, filterSize: 3,
              polarity: 'any', edgeSelect: 'nearest', edgeThreshold: 50,
              minEdgeScore: 0, subpixel: true,
              fitMethod: 'robust', maxResidualPx: 2, minInliers: 8,
              outlierReject: true, outputMode: 'lineA', angleRange: '360',
              angleOffset: 0, direction: false, originMode: 'lineMidpoint',
              frameW: 0, frameH: 0,
              judgeEnable: false, draw: true } },
  { key: 'bisector_motion', name: '角度定位·旋转角平分线', op: 'angle_locate',
    backendVideo: true, videoApi: '/api/examples/bisector-motion',
    videoProgressApi: '/api/examples/bisector-motion/progress',
    noGray: true, noTemplate: true,
    params: { mode: 'two_line', searchMode: 'auto',
              autoMinLengthPx: 300, autoHoughThreshold: 100, autoMaxGapPx: 20,
              caliperCount: 24, caliperLengthPx: 40, caliperWidth: 3, filterSize: 3,
              polarity: 'any', edgeSelect: 'nearest', edgeThreshold: 50,
              minEdgeScore: 0, subpixel: true,
              fitMethod: 'robust', maxResidualPx: 2, minInliers: 8,
              outlierReject: true, outputMode: 'bisector', bisectorSide: 'bright',
              angleRange: '360', angleOffset: 0, direction: false,
              originMode: 'intersection', frameW: 0, frameH: 0,
              judgeEnable: false, draw: true } },
  { key: 'circle_angle', sampleKey: 'circleangle', name: '圆角度标定·图片',
    op: 'angle_locate', noGray: true, noTemplate: true,
    params: { mode: 'single', searchMode: 'circle',
              circleParam1: 100, circleParam2: 30,
              circleMinRadius: 10, circleMaxRadius: 200, circleMinDist: 40,
              angleRange: '360', angleOffset: 0, direction: false,
              judgeEnable: true, judgeField: 'angle360', judgeOp: 'between',
              judgeLow: -1, judgeHigh: 1, draw: true } },
  { key: 'circle_angle_motion', name: '圆角度标定·旋转', op: 'angle_locate',
    backendVideo: true, videoApi: '/api/examples/circle-angle-motion',
    videoProgressApi: '/api/examples/circle-angle-motion/progress',
    noGray: true, noTemplate: true,
    params: { mode: 'single', searchMode: 'circle',
              circleParam1: 100, circleParam2: 30,
              circleMinRadius: 15, circleMaxRadius: 120, circleMinDist: 60,
              angleRange: '360', angleOffset: 0, direction: false,
              judgeEnable: false, draw: true } },
  { key: 'robot_output', sampleKey: 'circleangle', name: '机器人输出·模拟',
    op: 'angle_locate', noGray: true, noTemplate: true,
    params: { mode: 'single', searchMode: 'circle',
              circleParam1: 100, circleParam2: 30,
              circleMinRadius: 10, circleMaxRadius: 200, circleMinDist: 40,
              angleRange: '360', angleOffset: 0, direction: false,
              judgeEnable: false, draw: true },
    chain: [{ op: 'robot_output', params: {
              poseSource: 'n2', poseIndex: 0, format: 'json', angleMode: '360',
              angleOffset: 0, requireOk: false, draw: true } }] },
  { key: 'manual_calib4', sampleKey: 'manualcalib4', name: '手动4点标定图',
    op: 'gray', noGray: true, noTemplate: true, params: {},
    hint: '打开相机几何 → 平面标定，用鼠标点击四个十字点，世界坐标填 (0,0)/(80,0)/(80,50)/(0,50) mm，保存为 manual_demo' },
  { key: 'manual_feature', sampleKey: 'manualfeature', name: '不规则矩形特征匹配输出',
    op: 'feature_match',
    params: { matchMode: 'precise', minScore: 0.5, maxCount: 3, overlap: 50,
              angleMin: -20, angleMax: 20, angleStep: 2,
              scaleMin: 0.95, scaleMax: 1.05, scaleSteps: 3,
              roiX: 0, roiY: 0, roiW: 100, roiH: 100, searchMode: 'roi',
              expectedCount: 1, polarity: 'ignore', contrast: 30, feature: 1,
              thresholdMode: 'manual', speed: 4, sort: 'score', subpixel: true,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 1, judgeHigh: 1,
              draw: true, drawPoints: true, drawCenter: false,
              drawAngle: true, drawIndex: true },
    hint: '先完成「手动4点标定图」并把标定保存为 manual_demo，再运行本示例',
    chain: [
      { op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 1, draw: true } },
      { op: 'calib_transform', params: {
              calibId: 'manual_demo', poseSource: 'n2', poseIndex: 0,
              flipX: false, flipY: false, angleOffset: 0, draw: true } },
      { op: 'robot_output', params: {
              poseSource: 'n4', gateSource: 'n3', poseIndex: 0,
              format: 'json', angleMode: '360', angleOffset: 0,
              requireOk: true, draw: true } }
    ] },
  { key: 'feature_motion', name: '多目标特征匹配·旋转', op: 'feature_match',
    backendVideo: true, videoApi: '/api/examples/feature-motion',
    videoProgressApi: '/api/examples/feature-motion/progress',
    templateName: '示例·多目标特征模板',
    params: { matchMode: 'precise', minScore: 0.5, maxCount: 8, overlap: 60,
              angleMin: -180, angleMax: 180, angleStep: 5,
              scaleMin: 1.0, scaleMax: 1.0, scaleSteps: 1,
              roiX: 0, roiY: 0, roiW: 100, roiH: 100, searchMode: 'roi',
              expectedCount: 4, polarity: 'ignore', contrast: 30, feature: 1,
              thresholdMode: 'manual', speed: 4, sort: 'xy', subpixel: true,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 4, judgeHigh: 4,
              draw: true, drawPoints: true, drawCenter: false,
              drawAngle: true, drawIndex: true },
    hint: '每次生成 360 帧、10fps：每帧 4 个不规则四边形，期望匹配 4 个；需先在「手动4点标定图」保存 manual_demo，机器人输出第 1 个目标的标定世界坐标',
    chain: [
      { op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 4, draw: true } },
      { op: 'calib_transform', params: {
              calibId: 'manual_demo', poseSource: 'n2', poseIndex: 0,
              flipX: false, flipY: false, angleOffset: 0, draw: true } },
      { op: 'robot_output', params: {
              poseSource: 'n4', gateSource: 'n3', poseIndex: 0,
              format: 'json', angleMode: '360', angleOffset: 0,
              requireOk: true, draw: true } }
    ] },
  { key: 'contour',    sampleKey: 'contour1280center', name: '轮廓匹配',   op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, expectedCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: true, drawCenter: false, drawAngle: true, drawIndex: true } },
  { key: 'contour_align', sampleKey: 'contour1280center', name: '轮廓匹配 + 位置修正', op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, expectedCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: false, drawCenter: false, drawAngle: true, drawIndex: true },
    chain: [{ op: 'pose_align', params: { count: 1, padding: 8, draw: true } }] },
  // 测量/检测工具（M2）：不插入灰度节点，工具内部自行转换；无模板的示例 noTemplate=true
  { key: 'gray_area', sampleKey: 'grayarea', noGray: true, noTemplate: true,
    name: '灰度面积', op: 'gray_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              grayMin: 0, grayMax: 100, openSize: 0, minArea: 1000, maxArea: 0,
              mmPerPixel: 0.1, judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 230, judgeHigh: 250, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'areaMM2',
              op: 'between', low: 230, high: 250, draw: true } }] },
  { key: 'multi_roi', sampleKey: 'grayarea', noGray: true, noTemplate: true,
    name: '多 ROI + 屏蔽区', op: 'gray_area',
    params: { rois: JSON.stringify([
                { type: 'rect', x: 0.05, y: 0.05, w: 0.4, h: 0.4 },
                { type: 'rect', x: 0.5, y: 0.5, w: 0.3, h: 0.3 },
                { type: 'rect', exclude: true, x: 0.4, y: 0.35, w: 0.05, h: 0.1 }
              ]),
              grayMin: 0, grayMax: 100, openSize: 0, minArea: 100, maxArea: 0,
              mmPerPixel: 0.1, judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 72, judgeHigh: 77, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'areaMM2',
              op: 'between', low: 72, high: 77, draw: true } }] },
  { key: 'color_area', sampleKey: 'colorarea', noGray: true, noTemplate: true,
    name: '颜色面积·红', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 170, hMax: 10, sMin: 120, sMax: 255, vMin: 80, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'color_area_green', sampleKey: 'colorarea', noGray: true, noTemplate: true,
    name: '颜色面积·绿', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 35, hMax: 85, sMin: 80, sMax: 255, vMin: 50, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'color_area_blue', sampleKey: 'colorarea', noGray: true, noTemplate: true,
    name: '颜色面积·蓝', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 100, hMax: 130, sMin: 80, sMax: 255, vMin: 50, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'color_area_yellow', sampleKey: 'colorarea', noGray: true, noTemplate: true,
    name: '颜色面积·黄', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 20, hMax: 35, sMin: 100, sMax: 255, vMin: 100, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'color_area_multi', sampleKey: 'colorarea', noGray: true, noTemplate: true,
    name: '颜色面积·四色', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 170, hMax: 10, sMin: 120, sMax: 255, vMin: 80, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: false },
    chain: [
      { op: 'color_area', params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 35, hMax: 85, sMin: 80, sMax: 255, vMin: 50, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: false } },
      { op: 'color_area', params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 100, hMax: 130, sMin: 80, sMax: 255, vMin: 50, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: false } },
      { op: 'color_area', params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 20, hMax: 35, sMin: 100, sMax: 255, vMin: 100, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true } },
      colorAreaJudge('n2'),
      colorAreaJudge('n3'),
      colorAreaJudge('n4'),
      colorAreaJudge('n5')
    ] },
  { key: 'color_area_black', sampleKey: 'colorarea-bw', noGray: true, noTemplate: true,
    name: '颜色面积·黑', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 0, hMax: 180, sMin: 0, sMax: 255, vMin: 0, vMax: 50,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'color_area_white', sampleKey: 'colorarea-bw', noGray: true, noTemplate: true,
    name: '颜色面积·白', op: 'color_area',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              hMin: 0, hMax: 180, sMin: 0, sMax: 40, vMin: 220, vMax: 255,
              openSize: 0, minArea: 100, maxArea: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'areaMM2',
              judgeOp: 'between', judgeLow: 27, judgeHigh: 30, draw: true },
    chain: [colorAreaJudge()] },
  { key: 'gray_compare', sampleKey: 'graycompare', noGray: true, templateParam: 'reference',
    name: '灰度比对', op: 'gray_compare',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              diffMode: 'abs', diffThreshold: 10, minDiffArea: 4,
              diffOpenSize: 3, showDiff: true, drawDiffPoints: true,
              maxDiffPoints: 1200,
              judgeEnable: true, judgeField: 'ssim', judgeOp: 'ge',
              judgeLow: 0.90, judgeHigh: 1.0, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'ssim',
              op: 'ge', low: 0.90, draw: true } }] },
  { key: 'gray_compare_roi', sampleKey: 'graycompare', noGray: true, templateParam: 'reference',
    name: '灰度比对·ROI', op: 'gray_compare',
    params: { rois: JSON.stringify([
                { type: 'rect', x: 0.28, y: 0.23, w: 0.38, h: 0.55 }
              ]),
              diffMode: 'signed', diffThreshold: 10, diffLow: -10, diffHigh: 10,
              minDiffArea: 4, diffOpenSize: 3, showDiff: true,
              drawDiffPoints: true, maxDiffPoints: 1200,
              judgeEnable: true, judgeField: 'diffRatio', judgeOp: 'le',
              judgeLow: 0.05, judgeHigh: 0.05, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'diffRatio',
              op: 'le', low: 0.05, draw: true } }] },
  { key: 'color_presence', sampleKey: 'colorpresence', noGray: true, noTemplate: true,
    name: '颜色有无·绿盖', op: 'color_presence',
    params: { roiX: 34, roiY: 25, roiW: 32, roiH: 50,
              hMin: 35, hMax: 85, sMin: 120, sMax: 255, vMin: 50, vMax: 255,
              ratioMin: 3.0, openSize: 0, draw: true } },
  colorPresenceDemo('color_presence_red', '颜色有无·红',
    { roiX: 11, roiY: 18, roiW: 12, roiH: 19 },
    { hMin: 170, hMax: 10, sMin: 120, sMax: 255, vMin: 80, vMax: 255 }),
  colorPresenceDemo('color_presence_green', '颜色有无·绿',
    { roiX: 33, roiY: 18, roiW: 12, roiH: 19 },
    { hMin: 35, hMax: 85, sMin: 80, sMax: 255, vMin: 50, vMax: 255 }),
  colorPresenceDemo('color_presence_blue', '颜色有无·蓝',
    { roiX: 55, roiY: 18, roiW: 12, roiH: 19 },
    { hMin: 100, hMax: 130, sMin: 80, sMax: 255, vMin: 50, vMax: 255 }),
  colorPresenceDemo('color_presence_yellow', '颜色有无·黄',
    { roiX: 77, roiY: 18, roiW: 12, roiH: 19 },
    { hMin: 20, hMax: 35, sMin: 100, sMax: 255, vMin: 100, vMax: 255 }),
  colorPresenceDemo('color_presence_black', '颜色有无·黑',
    { roiX: 22, roiY: 63, roiW: 12, roiH: 19 },
    { hMin: 0, hMax: 180, sMin: 0, sMax: 255, vMin: 0, vMax: 50 }),
  colorPresenceDemo('color_presence_white', '颜色有无·白',
    { roiX: 66, roiY: 63, roiW: 12, roiH: 19 },
    { hMin: 0, hMax: 180, sMin: 0, sMax: 40, vMin: 220, vMax: 255 }),
  colorPresenceDemo('color_presence_missing_blue', '颜色有无·缺蓝',
    { roiX: 55, roiY: 18, roiW: 12, roiH: 19 },
    { hMin: 100, hMax: 130, sMin: 80, sMax: 255, vMin: 50, vMax: 255 },
    'colorpresence-missing'),
  { key: 'blob_count', sampleKey: 'blobcount', noGray: true, noTemplate: true,
    name: '斑点计数', op: 'blob_count',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              method: 'otsu', minArea: 100, maxArea: 2000, openSize: 0,
              invert: true, minCircularity: 0.7, maxCircularity: 1.0,
              minPerimeter: 0, maxPerimeter: 0, maxCount: 50,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 12, judgeHigh: 12, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 12, draw: true } }] },
  { key: 'blob_color', sampleKey: 'colorblob', noGray: true, noTemplate: true,
    name: '斑点计数·彩色', op: 'blob_count',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              colorMode: 'multi', colorFilter: 'all', bgTolerance: 25,
              minConfidence: 0.4, minArea: 100, maxArea: 5000, openSize: 3,
              minCircularity: 0.7, maxCircularity: 1.0,
              minPerimeter: 0, maxPerimeter: 0, maxCount: 50,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 12, judgeHigh: 12, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 12, draw: true } }] },
  { key: 'blob_color_bw', sampleKey: 'colorblob', noGray: true, noTemplate: true,
    name: '斑点计数·黑白', op: 'blob_count',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              colorMode: 'multi', colorFilter: 'black,white', bgTolerance: 25,
              minConfidence: 0.4, minArea: 100, maxArea: 5000, openSize: 3,
              minCircularity: 0.7, maxCircularity: 1.0,
              minPerimeter: 0, maxPerimeter: 0, maxCount: 50,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 4, judgeHigh: 4, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 4, draw: true } }] },
  { key: 'blob_color_black', sampleKey: 'colorblob', noGray: true, noTemplate: true,
    name: '斑点计数·黑斑', op: 'blob_count',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              colorMode: 'single', colorPreset: 'black', minArea: 100,
              maxArea: 5000, openSize: 3, minCircularity: 0.7,
              maxCircularity: 1.0, maxCount: 50,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 2, judgeHigh: 2, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 2, draw: true } }] },
  { key: 'blob_color_white', sampleKey: 'colorblob', noGray: true, noTemplate: true,
    name: '斑点计数·白斑', op: 'blob_count',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              colorMode: 'single', colorPreset: 'white', minArea: 100,
              maxArea: 5000, openSize: 3, minCircularity: 0.7,
              maxCircularity: 1.0, maxCount: 50,
              judgeEnable: true, judgeField: 'count', judgeOp: 'eq',
              judgeLow: 2, judgeHigh: 2, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 2, draw: true } }] },
  { key: 'feature_presence', sampleKey: 'featurepresence', noGray: true,
    name: '特征有无·全部', op: 'feature_presence',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              minScore: 0.6, expectedCount: 3,
              angleMin: -180, angleMax: 180, angleStep: 10,
              scaleMin: 1, scaleMax: 1, scaleSteps: 1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'present',
              op: 'equals', low: 1, draw: true } }] },
  { key: 'feature_presence_missing', sampleKey: 'featurepresence-missing', noGray: true,
    name: '特征有无·缺一个', op: 'feature_presence',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              minScore: 0.6, expectedCount: 3,
              angleMin: -180, angleMax: 180, angleStep: 10,
              scaleMin: 1, scaleMax: 1, scaleSteps: 1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'present',
              op: 'equals', low: 1, draw: true } }] },
  { key: 'feature_presence_single', sampleKey: 'featurepresence', noGray: true,
    name: '特征有无·单件', op: 'feature_presence',
    params: { roiX: 14, roiY: 34, roiW: 19, roiH: 32,
              minScore: 0.6, expectedCount: 1,
              angleMin: -180, angleMax: 180, angleStep: 10,
              scaleMin: 1, scaleMax: 1, scaleSteps: 1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'present',
              op: 'equals', low: 1, draw: true } }] },
  { key: 'width_measure', sampleKey: 'widthmeasure', noGray: true, noTemplate: true,
    name: '宽度测量', op: 'width_measure',
    params: { x1Pct: 30, y1Pct: 50, x2Pct: 70, y2Pct: 50, caliperWidth: 5,
              filterSize: 3, polarity: 'any', pairMode: 'first',
              edgeThreshold: 20, subpixel: true,
              mmPerPixel: 0.1, judgeEnable: true, judgeField: 'widthMM',
              judgeOp: 'between', judgeLow: 7.9, judgeHigh: 8.1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'widthMM',
              op: 'between', low: 7.9, high: 8.1, draw: true } }] },
  { key: 'spacing_measure', sampleKey: 'pitchmeasure', noGray: true, noTemplate: true,
    name: '间距/节距', op: 'spacing_measure',
    params: { x1Pct: 5, y1Pct: 50, x2Pct: 95, y2Pct: 50, caliperWidth: 5,
              filterSize: 3, polarity: 'darkToLight', pairMode: 'all',
              idealWidthPx: 24, widthTolPx: 8, maxResults: 16, expectedCount: 8,
              edgeThreshold: 20, subpixel: true, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'pitchMeanMM', judgeOp: 'between',
              judgeLow: 5.9, judgeHigh: 6.1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'pitchMeanMM',
              op: 'between', low: 5.9, high: 6.1, draw: true } }] },
  { key: 'spacing_measure_ng', sampleKey: 'pitchmeasure-ng', noGray: true, noTemplate: true,
    name: '间距/节距·缺针', op: 'spacing_measure',
    params: { x1Pct: 5, y1Pct: 50, x2Pct: 95, y2Pct: 50, caliperWidth: 5,
              filterSize: 3, polarity: 'darkToLight', pairMode: 'all',
              idealWidthPx: 24, widthTolPx: 8, maxResults: 16, expectedCount: 8,
              edgeThreshold: 20, subpixel: true, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'pitchMeanMM', judgeOp: 'between',
              judgeLow: 5.9, judgeHigh: 6.1, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'pitchMeanMM',
              op: 'between', low: 5.9, high: 6.1, draw: true } }] },
  { key: 'color_sequence', sampleKey: 'linesequence', noGray: true, noTemplate: true,
    name: '线序检测', op: 'color_sequence',
    params: { orientation: 'leftToRight', expectedSequence: '红,绿,蓝,黄,黑,白',
              minArea: 100, maxArea: 0, maxCount: 16, bgTolerance: 25,
              openSize: 3, minConfidence: 0.4, judgeEnable: true, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'match',
              op: 'equals', low: 1, draw: true } }] },
  { key: 'color_sequence_ng', sampleKey: 'linesequence-ng', noGray: true, noTemplate: true,
    name: '线序检测·错位', op: 'color_sequence',
    params: { orientation: 'leftToRight', expectedSequence: '红,绿,蓝,黄,黑,白',
              minArea: 100, maxArea: 0, maxCount: 16, bgTolerance: 25,
              openSize: 3, minConfidence: 0.4, judgeEnable: true, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'match',
              op: 'equals', low: 1, draw: true } }] },
  { key: 'parallel_line_measure', sampleKey: 'parallel', noGray: true, noTemplate: true,
    name: '平行线测量', op: 'parallel_line_measure',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              angleTolerance: 5, minLength: 80, houghThreshold: 60, maxGap: 10,
              cannyLow: 50, cannyHigh: 150, blurSize: 3,
              minDistancePx: 2, maxDistancePx: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'distanceMM', judgeOp: 'between',
              judgeLow: 7.8, judgeHigh: 8.2, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'distanceMM',
              op: 'between', low: 7.8, high: 8.2, draw: true } }] },
  { key: 'parallel_line_measure_ng', sampleKey: 'parallel-ng', noGray: true, noTemplate: true,
    name: '平行线测量·超差', op: 'parallel_line_measure',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100,
              angleTolerance: 5, minLength: 80, houghThreshold: 60, maxGap: 10,
              cannyLow: 50, cannyHigh: 150, blurSize: 3,
              minDistancePx: 2, maxDistancePx: 0, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'distanceMM', judgeOp: 'between',
              judgeLow: 7.8, judgeHigh: 8.2, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'distanceMM',
              op: 'between', low: 7.8, high: 8.2, draw: true } }] },
  { key: 'line_line_measure', sampleKey: 'parallel', noGray: true, noTemplate: true,
    name: '线线测量', op: 'hough_lines',
    params: { threshold: 60, minLength: 80, maxGap: 10, draw: true },
    chain: [
      { op: 'line_line_measure', params: { lineSourceA: 'n2', lineSourceB: 'n2',
              lineIndexA: 0, lineIndexB: 1, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'distanceMM', judgeOp: 'between',
              judgeLow: 7.8, judgeHigh: 8.2, draw: true } },
      { op: 'condition', params: { source: 'n3', field: 'distanceMM',
              op: 'between', low: 7.8, high: 8.2, draw: true } }
    ] },
  { key: 'line_circle_measure', sampleKey: 'geometry', noGray: true, noTemplate: true,
    name: '线圆测量', op: 'hough_lines',
    params: { threshold: 50, minLength: 100, maxGap: 10, draw: true },
    chain: [
      { op: 'min_circle', params: { prep: 'otsu', minArea: 4000, maxCount: 10 } },
      { op: 'line_circle_measure', params: { lineSource: 'n2', lineIndex: 0,
              circleSource: 'n3', circleIndex: -1, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'distanceMM', judgeOp: 'between',
              judgeLow: 13.0, judgeHigh: 13.5, draw: true } },
      { op: 'condition', params: { source: 'n4', field: 'distanceMM',
              op: 'between', low: 13.0, high: 13.5, draw: true } }
    ] },
  { key: 'caliper_array', sampleKey: 'pitchmeasure', noGray: true, noTemplate: true,
    name: '多卡尺阵列', op: 'caliper_array',
    params: { x1Pct: 14.3, y1Pct: 50, x2Pct: 79.9, y2Pct: 50, count: 8,
              caliperAngle: 0, caliperLengthPx: 48, caliperWidth: 3, filterSize: 1,
              polarity: 'darkToLight', pairMode: 'nearest', idealWidthPx: 24,
              widthTolPx: 8, minEdgeScore: 0, expectedCount: 8,
              edgeThreshold: 20, subpixel: true, mmPerPixel: 0.1,
              judgeEnable: true, judgeField: 'widthMeanMM', judgeOp: 'between',
              judgeLow: 2.3, judgeHigh: 2.5, draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'widthMeanMM',
              op: 'between', low: 2.3, high: 2.5, draw: true } }] },
  { key: 'code_read', sampleKey: 'coderead', noGray: true, noTemplate: true,
    name: '读码识别', op: 'code_read',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100, qr: true, barcode: true,
              judgeEnable: true, expectedCount: 2, expectedText: '', draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count',
              op: 'expectedCount', low: 2, draw: true } }] },
  { key: 'ocr', sampleKey: 'ocr', noGray: true, noTemplate: true,
    name: '字符识别', op: 'ocr',
    params: { roiX: 0, roiY: 0, roiW: 100, roiH: 100, polarity: 'darkOnLight',
              threshold: 0, minConfidence: 0.45, minArea: 10,
              judgeEnable: true, expectedText: 'A1B2C3', textMatch: 'equals', draw: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'text',
              op: 'equals', text: 'A1B2C3', draw: true } }] },
  { key: 'compare',    name: '直方图比较', op: 'compare_hist',
    params: { method: 'corr', bins: 64, threshold: 0.5 } },
  { key: 'psnr',       name: 'PSNR 质量',  op: 'psnr',
    params: { threshold: 25, overlay: true } },
  { key: 'ssim',       name: '结构相似性', op: 'ssim',
    params: { win: 11, threshold: 0.5, heatmap: true, overlay: true } },
  { key: 'hash',       name: '图像哈希',   op: 'img_hash',
    params: { method: 'phash', maxDist: 12 } },
  { key: 'indmatch', sampleKey: 'indmatch', name: '工业件匹配', op: 'template_match',
    params: { method: 'ccoeff', threshold: 0.6, maxCount: 5, scaleMin: 0.8, scaleMax: 1.2, scaleSteps: 9, draw: true } },
  // 灰度匹配（NCC · 对齐 VisionMaster）：旋转 + 金字塔 + 亚像素，场景/模板由后端自动生成
  { key: 'graymatch', sampleKey: 'gray-match', name: '灰度匹配·旋转工件', op: 'template_match',
    genSceneKey: 'gray-match',
    genTemplateUrl: '/api/demo/scene/gray-match/template', genTemplateName: '示例·灰度匹配模板',
    desc: '4 个旋转工件的角度定位（NCC 灰度匹配 + 金字塔）', chips: ['位置', '角度', '编号', '判定'],
    params: { method: 'ccoeff', threshold: 0.7, maxCount: 4, scaleMin: 1.0, scaleMax: 1.0, scaleSteps: 1,
              angleMin: -70, angleMax: 70, angleStep: 5, pyramid: 2, maxOverlap: 50,
              searchMode: 'all', sort: 'score', subpixel: true, timeoutMs: 0,
              draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'expectedCount', low: 4, draw: true } }],
    hint: '灰度匹配（NCC）· 旋转工件：输出分数 / 中心 / 角度；角度范围、步长、金字塔可在参数面板调整' },
  { key: 'graymatchmask', sampleKey: 'gray-match-mask', name: '灰度匹配·抗遮挡（掩膜）', op: 'template_match',
    genSceneKey: 'gray-match-mask',
    genTemplateUrl: '/api/demo/scene/gray-match-mask/template', genTemplateName: '示例·灰度匹配掩膜模板',
    genMaskUrl: '/api/demo/scene/gray-match-mask/mask', genMaskName: '示例·灰度匹配掩膜',
    desc: '工件局部带可变标签/反光区：掩膜屏蔽干扰区后稳定定位', chips: ['位置', '角度', '掩膜', '判定'],
    params: { method: 'ccoeff', threshold: 0.7, maxCount: 3, scaleMin: 1.0, scaleMax: 1.0, scaleSteps: 1,
              angleMin: -65, angleMax: 65, angleStep: 5, pyramid: 2, maxOverlap: 50,
              searchMode: 'all', sort: 'score', subpixel: true, timeoutMs: 0,
              draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'expectedCount', low: 3, draw: true } }],
    hint: '模板掩膜（屏蔽区）：白=参与匹配，黑=忽略；示例工件局部标签区随实例变化，未掩膜时分数下降，掩膜后 3/3 稳定命中' },
  // 视频示例放在最后：生成耗时较长，选中后显示实时进度。
  { key: 'contour_video', sampleKey: 'contour1280center', backendVideo: true,
    name: '轮廓匹配（运动视频）', op: 'contour_match',
    params: { angleMin: -180, angleMax: 180, angleStep: 2,
              scaleMin: 0.9, scaleMax: 1.1, scaleSteps: 6,
              minScore: 0.4, maxCount: 20, overlap: 80, sort: 'xy',
              contrast: 30, speed: 8, feature: 1,
              draw: true, drawCenter: false, drawAngle: true, drawIndex: true } }
]

let demoLoading = false          // 防重入
const demoDialog = ref(false)    // 选择匹配类型的弹窗
const demoChoice = ref('det-scratch')      // 当前选中的示例
const demoType = ref('detect')   // 弹窗左侧选中的训练类型；'classic' = 传统 / 视频示例

// ---- YOLO 训练类型示例（五类 × 5 = 25 个；数据集与测试样本由后端 /api/demo/* 自动生成）----
// 数据集与示例模型命名见 TRAIN_TASK_META（示例·xxx / 示例·xxx v1），旧示例模型通过 modelMatch 兜底兼容。
const YOLO_OP = { detect: 'yolo_detect', classify: 'yolo_cls', segment: 'yolo_seg', pose: 'yolo_pose', obb: 'yolo_obb' }
const yoloDemo = o => ({ noGray: true, noTemplate: true, needsYoloModel: true, op: YOLO_OP[o.task], ...o })
const YOLO_DEMOS = [
  // 目标检测 detect —— 示例·表面缺陷（划痕 / 污渍 / 凹坑 / 裂纹 / 工件）
  yoloDemo({ key: 'det-scratch', task: 'detect', name: '划痕检测', sceneKey: 'det-scratch',
    desc: '金属板划痕检出即 NG', chips: ['位置', '编号', '判定'],
    modelName: '示例·表面缺陷 v1', modelMatch: '示例·表面缺陷|industrial',
    params: { conf: 0.25, iou: 0.25, imgsz: 448, maxCount: 50, classFilter: '划痕',
              draw: true, drawCenter: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '目标检测 · 划痕：命中数 > 0 判 NG；中心坐标 / 序号可开关' }),
  yoloDemo({ key: 'det-stain', task: 'detect', name: '污渍检测', sceneKey: 'det-stain',
    desc: '油污斑块检出即 NG', chips: ['位置', '编号', '判定'],
    modelName: '示例·表面缺陷 v1', modelMatch: '示例·表面缺陷|industrial',
    params: { conf: 0.25, iou: 0.3, imgsz: 448, maxCount: 50, classFilter: '污渍',
              draw: true, drawCenter: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '目标检测 · 污渍：命中数 > 0 判 NG' }),
  yoloDemo({ key: 'det-dent', task: 'detect', name: '凹坑检测', sceneKey: 'det-dent',
    desc: '圆形凹坑检出即 NG', chips: ['位置', '编号', '判定'],
    modelName: '示例·表面缺陷 v1', modelMatch: '示例·表面缺陷|industrial',
    params: { conf: 0.25, iou: 0.3, imgsz: 448, maxCount: 50, classFilter: '凹坑',
              draw: true, drawCenter: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '目标检测 · 凹坑：命中数 > 0 判 NG' }),
  yoloDemo({ key: 'det-crack', task: 'detect', name: '裂纹检测', sceneKey: 'det-crack',
    desc: '锯齿裂纹检出即 NG', chips: ['位置', '编号', '判定'],
    modelName: '示例·表面缺陷 v1', modelMatch: '示例·表面缺陷|industrial',
    params: { conf: 0.25, iou: 0.3, imgsz: 448, maxCount: 50, classFilter: '裂纹',
              draw: true, drawCenter: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '目标检测 · 裂纹：命中数 > 0 判 NG' }),
  yoloDemo({ key: 'det-workpiece', task: 'detect', name: '工件定位', sceneKey: 'det-workpiece',
    desc: '4 个工件定位：X/Y 中心 + 长边角度', chips: ['位置', '角度', '编号', '判定'],
    modelName: '示例·表面缺陷 v1', modelMatch: '示例·表面缺陷|industrial',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '工件',
              draw: true, drawCenter: true, drawIndex: true,
              estimateAngle: true, drawAngle: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'expectedCount', low: 4, draw: true } }],
    hint: '目标检测 · 工件定位：数量应为 4；输出编号、X/Y 中心与长边角度（-90~90°），可接测量或机器人' }),
  // 整图分类 classify —— 示例·外观分类（正面 / 反面 / 划伤 / 污渍 / 缺角）
  yoloDemo({ key: 'cls-front', task: 'classify', name: '正反面·正面', sceneKey: 'cls-front',
    desc: '整图判定「正面」', chips: ['概率条', '判定'],
    modelName: '示例·外观分类 v1', modelMatch: '示例·外观分类|frontback',
    params: { expected: '正面', minConf: 0.5, draw: true, drawProb: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'hit', op: 'equals', low: 1, draw: true } }],
    hint: '整图分类 · 正面：Top-1 应为「正面」且置信度达标' }),
  yoloDemo({ key: 'cls-back', task: 'classify', name: '正反面·反面', sceneKey: 'cls-back',
    desc: '整图判定「反面」', chips: ['概率条', '判定'],
    modelName: '示例·外观分类 v1', modelMatch: '示例·外观分类|frontback',
    params: { expected: '反面', minConf: 0.5, draw: true, drawProb: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'hit', op: 'equals', low: 1, draw: true } }],
    hint: '整图分类 · 反面：Top-1 应为「反面」' }),
  yoloDemo({ key: 'cls-scratch', task: 'classify', name: '表面划伤分类', sceneKey: 'cls-scratch',
    desc: '整图判定「划伤」不良', chips: ['概率条', '判定'],
    modelName: '示例·外观分类 v1', modelMatch: '示例·外观分类|frontback',
    params: { expected: '划伤', minConf: 0.5, draw: true, drawProb: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'hit', op: 'equals', low: 1, draw: true } }],
    hint: '整图分类 · 划伤：Top-1 应为「划伤」' }),
  yoloDemo({ key: 'cls-stain', task: 'classify', name: '表面污渍分类', sceneKey: 'cls-stain',
    desc: '整图判定「污渍」不良', chips: ['概率条', '判定'],
    modelName: '示例·外观分类 v1', modelMatch: '示例·外观分类|frontback',
    params: { expected: '污渍', minConf: 0.5, draw: true, drawProb: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'hit', op: 'equals', low: 1, draw: true } }],
    hint: '整图分类 · 污渍：Top-1 应为「污渍」' }),
  yoloDemo({ key: 'cls-chip', task: 'classify', name: '缺角不良分类', sceneKey: 'cls-chip',
    desc: '整图判定「缺角」不良', chips: ['概率条', '判定'],
    modelName: '示例·外观分类 v1', modelMatch: '示例·外观分类|frontback',
    params: { expected: '缺角', minConf: 0.5, draw: true, drawProb: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'hit', op: 'equals', low: 1, draw: true } }],
    hint: '整图分类 · 缺角：Top-1 应为「缺角」' }),
  // 实例分割 segment —— 示例·缺陷分割（划痕 / 污渍 / 凹坑 / 裂纹 / 缺口）
  yoloDemo({ key: 'seg-scratch', task: 'segment', name: '划痕分割', sceneKey: 'seg-scratch',
    desc: '划痕掩膜、面积与主轴角度', chips: ['质心', '角度', '判定'],
    modelName: '示例·缺陷分割 v1', modelMatch: '示例·缺陷分割|demoseg|划痕分割',
    params: { conf: 0.3, iou: 0.3, imgsz: 448, maxCount: 20, classFilter: '划痕',
              maskThresh: 0.5, minArea: 0, draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '实例分割 · 划痕：输出掩膜面积 / 质心 / 主轴角度' }),
  yoloDemo({ key: 'seg-stain', task: 'segment', name: '污渍分割', sceneKey: 'seg-stain',
    desc: '污渍轮廓与面积占比', chips: ['质心', '角度', '判定'],
    modelName: '示例·缺陷分割 v1', modelMatch: '示例·缺陷分割|demoseg|划痕分割',
    params: { conf: 0.3, iou: 0.3, imgsz: 448, maxCount: 20, classFilter: '污渍',
              maskThresh: 0.5, minArea: 0, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '实例分割 · 污渍：输出掩膜面积与占比' }),
  yoloDemo({ key: 'seg-dent', task: 'segment', name: '凹坑分割', sceneKey: 'seg-dent',
    desc: '凹坑掩膜与面积', chips: ['质心', '角度', '判定'],
    modelName: '示例·缺陷分割 v1', modelMatch: '示例·缺陷分割|demoseg|划痕分割',
    params: { conf: 0.3, iou: 0.3, imgsz: 448, maxCount: 20, classFilter: '凹坑',
              maskThresh: 0.5, minArea: 0, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '实例分割 · 凹坑：输出掩膜面积与占比' }),
  yoloDemo({ key: 'seg-crack', task: 'segment', name: '裂纹分割', sceneKey: 'seg-crack',
    desc: '裂纹掩膜与主轴角度', chips: ['质心', '角度', '判定'],
    modelName: '示例·缺陷分割 v1', modelMatch: '示例·缺陷分割|demoseg|划痕分割',
    params: { conf: 0.3, iou: 0.3, imgsz: 448, maxCount: 20, classFilter: '裂纹',
              maskThresh: 0.5, minArea: 0, draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '实例分割 · 裂纹：输出掩膜 / 主轴角度' }),
  yoloDemo({ key: 'seg-chip', task: 'segment', name: '缺口分割', sceneKey: 'seg-chip',
    desc: '边缘缺口掩膜与面积', chips: ['质心', '角度', '判定'],
    modelName: '示例·缺陷分割 v1', modelMatch: '示例·缺陷分割|demoseg|划痕分割',
    params: { conf: 0.3, iou: 0.3, imgsz: 448, maxCount: 20, classFilter: '缺口',
              maskThresh: 0.5, minArea: 0, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '实例分割 · 缺口：输出掩膜面积与占比' }),
  // 姿态关键点 pose —— 示例·机构姿态（拨杆 / 指针 / 旋钮 / 夹爪 / 连杆；关键点：轴心/杆端/基准点）
  yoloDemo({ key: 'pose-lever', task: 'pose', name: '拨杆角度', sceneKey: 'pose-lever',
    desc: '轴心 / 杆端 / 基准点，拨杆角度约 28°', chips: ['坐标', '角度', '判定'],
    modelName: '示例·机构姿态 v1', modelMatch: '示例·机构姿态|demopose|拨杆',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 20, classFilter: '拨杆',
              kptConf: 0.5, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'angle', op: 'between', low: 13, high: 43, draw: true } }],
    hint: '姿态关键点 · 拨杆：角度应在 13~43°（真值 28°，允差 ±15°）' }),
  yoloDemo({ key: 'pose-gauge', task: 'pose', name: '指针角度', sceneKey: 'pose-gauge',
    desc: '表盘指针角度约 35°', chips: ['坐标', '角度', '判定'],
    modelName: '示例·机构姿态 v1', modelMatch: '示例·机构姿态|demopose|拨杆',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 20, classFilter: '指针',
              kptConf: 0.5, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'angle', op: 'between', low: 20, high: 50, draw: true } }],
    hint: '姿态关键点 · 指针：角度应在 20~50°（真值 35°，允差 ±15°）' }),
  yoloDemo({ key: 'pose-knob', task: 'pose', name: '旋钮档位', sceneKey: 'pose-knob',
    desc: '旋钮指示角度约 45°', chips: ['坐标', '角度', '判定'],
    modelName: '示例·机构姿态 v1', modelMatch: '示例·机构姿态|demopose|拨杆',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 20, classFilter: '旋钮',
              kptConf: 0.5, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'angle', op: 'between', low: 20, high: 70, draw: true } }],
    hint: '姿态关键点 · 旋钮：角度应在 20~70°（真值 45°，允差 ±25°，指示线短、角度误差偏大）' }),
  yoloDemo({ key: 'pose-gripper', task: 'pose', name: '夹爪开合', sceneKey: 'pose-gripper',
    desc: '夹爪单边张角约 30°', chips: ['坐标', '角度', '判定'],
    modelName: '示例·机构姿态 v1', modelMatch: '示例·机构姿态|demopose|拨杆',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 20, classFilter: '夹爪',
              kptConf: 0.5, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'angle', op: 'between', low: 15, high: 45, draw: true } }],
    hint: '姿态关键点 · 夹爪：张角应在 15~45°（真值 30°，允差 ±15°）' }),
  yoloDemo({ key: 'pose-link', task: 'pose', name: '连杆摆角', sceneKey: 'pose-link',
    desc: '连杆摆角约 42°', chips: ['坐标', '角度', '判定'],
    modelName: '示例·机构姿态 v1', modelMatch: '示例·机构姿态|demopose|拨杆',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 20, classFilter: '连杆',
              kptConf: 0.5, draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'angle', op: 'between', low: 27, high: 57, draw: true } }],
    hint: '姿态关键点 · 连杆：摆角应在 27~57°（真值 42°，允差 ±15°）' }),
  // 旋转框 obb —— 示例·旋转框定位（长条 / 板件 / 标签 / 连接器 / 包装盒）
  yoloDemo({ key: 'obb-bar', task: 'obb', name: '斜放长条', sceneKey: 'obb-bar',
    desc: '4 根斜放长条的旋转框与角度', chips: ['位置', '角度', '编号', '判定'],
    modelName: '示例·旋转框定位 v1', modelMatch: '示例·旋转框定位|demoobb|斜放',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '长条',
              draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '旋转框 · 长条：输出 cx/cy/w/h/angle' }),
  yoloDemo({ key: 'obb-plate', task: 'obb', name: '斜放板件', sceneKey: 'obb-plate',
    desc: '斜放板件定位与角度', chips: ['位置', '角度', '判定'],
    modelName: '示例·旋转框定位 v1', modelMatch: '示例·旋转框定位|demoobb|斜放',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '板件',
              draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '旋转框 · 板件：输出带角度旋转框' }),
  yoloDemo({ key: 'obb-label', task: 'obb', name: '斜放标签', sceneKey: 'obb-label',
    desc: '斜放标签角度检测', chips: ['位置', '角度', '判定'],
    modelName: '示例·旋转框定位 v1', modelMatch: '示例·旋转框定位|demoobb|斜放',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '标签',
              draw: true, drawCenter: true, drawAngle: true, drawIndex: false },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 1, high: 99, draw: true } }],
    hint: '旋转框 · 标签：输出带角度旋转框' }),
  yoloDemo({ key: 'obb-connector', task: 'obb', name: '斜放连接器', sceneKey: 'obb-connector',
    desc: '5 个连接器计数与角度', chips: ['位置', '角度', '编号', '判定'],
    modelName: '示例·旋转框定位 v1', modelMatch: '示例·旋转框定位|demoobb|斜放',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '连接器',
              draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'expectedCount', low: 5, draw: true } }],
    hint: '旋转框 · 连接器：数量应为 5' }),
  yoloDemo({ key: 'obb-mixed', task: 'obb', name: '斜放工件混检', sceneKey: 'obb-mixed',
    desc: '五类工件混合检测（各 1 个）', chips: ['位置', '角度', '编号', '判定'],
    modelName: '示例·旋转框定位 v1', modelMatch: '示例·旋转框定位|demoobb|斜放',
    params: { conf: 0.25, iou: 0.45, imgsz: 448, maxCount: 50, classFilter: '',
              draw: true, drawCenter: true, drawAngle: true, drawIndex: true },
    chain: [{ op: 'condition', params: { source: 'n2', field: 'count', op: 'between', low: 4, high: 6, draw: true } }],
    hint: '旋转框 · 混检：五类各 1 个，按类别计数' })
]

// 示例模型与示例数据集状态：打开弹窗时查询，卡片 / 类型行上直接标出「就绪 / 待训练」。
const demoModels = ref([])
const demoCatalog = ref(null)
function findDemoModel(d) {
  if (!d || !d.needsYoloModel) return null
  const want = d.task || d.modelTask || 'detect'
  const re = d.modelMatch ? new RegExp(d.modelMatch, 'i') : null
  const list = demoModels.value.filter(m => (m.task || 'detect') === want)
  // 优先精确匹配示例模型名（示例·xxx v1），其次按正则兜底旧模型
  if (d.modelName) {
    const exact = list.find(m => m.name === d.modelName || m.id === d.modelName)
    if (exact) return exact
  }
  if (re) return list.find(m => re.test(m.id || '') || re.test(m.name || '')) || null
  return null
}
async function refreshDemoModels() {
  try { demoModels.value = await api.get('/api/ai/models') } catch (e) { /* 后端未就绪时保留空列表 */ }
}
async function refreshDemoCatalog() {
  try { demoCatalog.value = await api.get('/api/demo/catalog') } catch (e) { demoCatalog.value = null }
}
function catalogDataset(task) {
  const c = demoCatalog.value
  if (!c || !Array.isArray(c.datasets)) return null
  return c.datasets.find(x => x.task === task) || null
}
// 五类训练类型 → 5 个示例（顺序：检测 → 分类 → 分割 → 姿态 → 旋转框）
const demoTaskGroups = computed(() => TRAIN_TASK_ORDER.map(task => ({
  task, ...taskMeta(task),
  items: YOLO_DEMOS.filter(d => d.task === task)
})))
const demoTypeItems = computed(() => {
  const g = demoTaskGroups.value.find(x => x.task === demoType.value)
  return g ? g.items : []
})
const demoClassic = computed(() => DEMO_SCHEMES.filter(d => !d.backendVideo))
const demoVideos = computed(() => DEMO_SCHEMES.filter(d => d.backendVideo))
const demoSelected = computed(() =>
  YOLO_DEMOS.find(d => d.key === demoChoice.value) ||
  DEMO_SCHEMES.find(d => d.key === demoChoice.value) || null)
const demoSelectedModel = computed(() => findDemoModel(demoSelected.value))
const demoMissingModel = computed(() => !!(demoSelected.value && demoSelected.value.task && !demoSelectedModel.value))
function demoTaskLabel(d) {
  return d && d.task ? taskMeta(d.task).label : ''
}
function demoTypeDatasetReady(task) {
  const ds = catalogDataset(task)
  return !!(ds && ds.complete)
}
function demoTypeDatasetText(task) {
  const ds = catalogDataset(task)
  if (!ds || !ds.exists) return '数据集未生成'
  return ds.complete ? '数据集就绪' : '数据集不完整'
}
function demoTypeModelReady(task) {
  return YOLO_DEMOS.some(d => d.task === task && findDemoModel(d))
}
// 幂等生成缺失的示例数据集并等待完成（通常几秒）
async function ensureDemoDataset(task) {
  await refreshDemoCatalog()
  if (demoTypeDatasetReady(task)) return true
  try {
    await api.post('/api/demo/datasets', { tasks: [task], force: false })
  } catch (e) { /* 已在生成中时忽略，继续轮询进度 */ }
  for (let i = 0; i < 240; ++i) {
    await new Promise(r => setTimeout(r, 500))
    try {
      const p = await api.get('/api/demo/datasets/progress')
      if (p && p.error) {
        ElMessage.warning('示例数据生成失败: ' + p.error)
        return false
      }
      if (p && !p.running) break
    } catch (e) { /* 忽略轮询失败 */ }
  }
  await refreshDemoCatalog()
  return demoTypeDatasetReady(task)
}
const dsWorkspaceRef = ref(null)
function goTrainForDemo() {
  const d = demoSelected.value
  demoDialog.value = false
  if (!d) return
  const meta = taskMeta(d.task)
  workspaceMode.value = 'dataset'
  nextTick(() => {
    if (dsWorkspaceRef.value && dsWorkspaceRef.value.selectByName) {
      dsWorkspaceRef.value.selectByName(meta.dataset)
    }
  })
  ElMessage({ type: 'info', duration: 9000, showClose: true,
    message: `已选中数据集「${meta.dataset}」；建议模型名「${meta.modelName}」，训练完成后回「方案」页生成示例` })
}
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
const genProgressApi = ref('/api/examples/contour-motion/progress')
let genPollTimer = null

function scheduleGenPoll() {
  genPollTimer = setTimeout(pollGenProgress, 120)
}
async function pollGenProgress() {
  genPollTimer = null
  if (!videoGenDlg.value) return
  try {
    const p = await api.get(genProgressApi.value)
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

async function openDemoDialog() {
  // 先取模型与示例数据集状态再开弹窗，避免打开后二次渲染（类型行/卡片状态稳定后再交互）
  await refreshDemoModels()
  await refreshDemoCatalog()
  // 优先定位到第一个「模型已就绪」的训练类型示例；否则回到默认示例
  const readyDemo = YOLO_DEMOS.find(d => findDemoModel(d))
  if (readyDemo) {
    demoChoice.value = readyDemo.key
    demoType.value = readyDemo.task
  } else {
    demoChoice.value = 'det-scratch'
    demoType.value = 'detect'
  }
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

// 自动生成的示例资产（场景模板 / 掩膜）：同名同类型已存在则复用，避免重复上传
async function ensureDemoAsset(url, name, kind = 'template') {
  const hit = (state.templates || []).find(
    t => t.name === name && (t.kind || 'template') === kind
  )
  if (hit) return { id: hit.id, name }
  const resp = await fetch(url)
  if (!resp.ok) throw new Error(`资产图生成失败: ${url}`)
  const res = await api.upload(
    `/api/templates?name=${encodeURIComponent(name)}&group=${encodeURIComponent('内置示例')}&kind=${encodeURIComponent(kind)}`,
    await resp.blob()
  )
  await refreshTemplates()
  return { id: res.id, name }
}

async function generateDemo(key) {
  if (demoLoading) return
  demoLoading = true
  const yd = YOLO_DEMOS.find(x => x.key === key)
  const d = yd || DEMO_SCHEMES.find(x => x.key === key) || DEMO_SCHEMES[0]
  const isVideoDemo = !!d.backendVideo
  if (isVideoDemo) {
    genProgressApi.value = d.videoProgressApi || '/api/examples/contour-motion/progress'
    startVideoGenProgress()
  }
  try {
    const sampleKey = d.sampleKey || d.key
    let sourceName = ''
    let videoAsset = ''
    let yoloModelId = ''
    if (yd) {
      // 1) 示例数据集（缺失时自动生成，通常几秒；幂等）
      const dsOk = await ensureDemoDataset(d.task)
      if (!dsOk) {
        ElMessage.warning(`示例数据集「${taskMeta(d.task).dataset}」未就绪，无法生成示例`)
        return
      }
      // 2) 匹配示例模型（与弹窗「模型就绪」状态一致）
      await refreshDemoModels()
      const hit = findDemoModel(d)
      if (!hit) {
        const meta = taskMeta(d.task)
        ElMessage.warning(`未找到「${meta.label}」示例模型（建议模型名「${meta.modelName}」）：请到「标注训练」页用数据集「${meta.dataset}」训练`)
        return
      }
      yoloModelId = hit.id
      // 3) 自动生成测试场景（后端 OpenCV 绘制，缓存到 data/demo/scenes）
      const resp = await fetch(`/api/demo/scene/${d.sceneKey}`)
      if (!resp.ok) throw new Error(`示例场景生成失败: ${d.sceneKey}`)
      const blob = await resp.blob()
      const fname = `${d.sceneKey}.png`
      await api.upload('/api/source/upload?name=' + fname, blob)
      await refreshSources()
      sourceName = fname
    } else if (d.needsYoloModel) {
      // 兼容旧示例：按训练类型 + 名称/ID 匹配
      try { demoModels.value = await api.get('/api/ai/models') } catch (e) { /* 用上次缓存 */ }
      const hit = findDemoModel(d)
      if (!hit) {
        const meta = taskMeta(d.modelTask || 'detect')
        ElMessage.warning(`未找到「${meta.label}」示例模型：请先到「标注训练」页用数据集「${meta.dataset}」训练${meta.label}模型`)
        return
      }
      yoloModelId = hit.id
    }
    if (d.backendVideo) {
      // 由后端实时绘制 100 帧并编码 MP4；模板也由同一次绘制生成，
      // 不依赖预生成视频、Python 或静态示例模板。
      const st = await api.post(d.videoApi || '/api/examples/contour-motion', {})
      sourceName = st.videoName || 'contour_motion_demo.mp4'
      videoAsset = st.asset || ''
      videoGenPercent.value = Math.max(videoGenPercent.value, 98)
      videoGenStage.value = '视频已生成，正在加载…'
      await refreshTemplates()
      await refreshSources()
    } else if (!yd) {
      // classic 示例：静态样本图 或 后端自动生成场景（graymatch）
      let blob, fname;
      if (d.genSceneKey) {
        const resp = await fetch(`/api/demo/scene/${d.genSceneKey}`);
        if (!resp.ok) throw new Error(`示例场景生成失败: ${d.genSceneKey}`);
        blob = await resp.blob();
        fname = `${d.genSceneKey}.png`;
      } else {
        const scene = `/samples/ex-${sampleKey}-scene.png`;
        blob = await fetch(scene).then(r => {
          if (!r.ok) throw new Error(`场景图缺失: ${sampleKey}`);
          return r.blob();
        });
        fname = scene.split('/').pop();
      }
      await api.upload('/api/source/upload?name=' + fname, blob);
      await refreshSources();
      sourceName = fname;
    }
    const tpl = d.noTemplate
      ? null
      : (videoAsset
          ? { id: videoAsset, name: d.templateName || '示例·运动视频轮廓' }
          : (d.genTemplateUrl
              ? await ensureDemoAsset(d.genTemplateUrl, d.genTemplateName, 'template')
              : await registerSampleTemplate(sampleKey)))
    const mask = d.genMaskUrl
      ? await ensureDemoAsset(d.genMaskUrl, d.genMaskName, 'mask')
      : null
    await loadSource()

    // 管线：数据源 →（可选灰度）→ 工具算子 →（可选后续算子）。
    // noGray=true 的工具内部自行做灰度/颜色转换；noTemplate=true 的示例不需要模板资产。
    const nodes = [{ id: 's1', type: 'source', name: sourceName, position: { x: 60, y: 268 } }]
    const edges = []
    let prev = 's1'
    const opX = d.noGray ? 500 : 800
    if (!d.noGray) {
      nodes.push({ id: 'n1', op: 'gray', params: {}, position: { x: 430, y: 300 } })
      edges.push({ source: 's1', target: 'n1', type: 'default' })
      prev = 'n1'
    }
    const opParams = { ...d.params }
    if (tpl) opParams[d.templateParam || 'asset'] = tpl.id
    if (mask) opParams.mask = mask.id
    if (yoloModelId) opParams.aiModel = yoloModelId
    nodes.push({ id: 'n2', op: d.op, params: opParams, position: { x: opX, y: 210 } })
    edges.push({ source: prev, target: 'n2', type: 'default' })
    prev = 'n2'
    ;(d.chain || []).forEach((step, i) => {
      const id = `n${i + 3}`
      nodes.push({
        id, op: step.op, params: { ...(step.params || {}) },
        position: { x: opX + (i + 1) * 300, y: 210 }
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
    ElMessage.success(`已生成「${name}」${d.needsYoloModel ? `（${demoTaskLabel(d)}）` : ''}，可自由编辑`)
    if (d.hint) {
      ElMessage({ message: d.hint, type: 'info', duration: 8000, showClose: true })
    }
    if (isVideoDemo) finishVideoGenProgress(true)
  } catch (err) {
    if (isVideoDemo) finishVideoGenProgress(false)
    ElMessage.error('示例生成失败: ' + err.message)
  } finally {
    demoLoading = false
  }
}

function onSchemeSelect(id) { switchScheme(id) }

/* ---------------- 标注训练 → 创建方案 ---------------- */
async function onUseTrainedModel(payload) {
  if (!payload || !payload.modelId) return
  try {
    if (!payload.datasetId || !payload.imageId) {
      ElMessage.warning('数据集没有可用图片，无法创建方案')
      return
    }
    const r = await fetch(`/api/datasets/${payload.datasetId}/images/${payload.imageId}`)
    if (!r.ok) throw new Error('数据集图片读取失败')
    const blob = await r.blob()
    const fname = payload.imageName || `${payload.imageId}.jpg`
    await api.upload('/api/source/upload?name=' + encodeURIComponent(fname), blob)
    try { await loadSource() } catch (e) { /* 忽略刷新失败 */ }

    const task = payload.task || 'detect'
    const labels = payload.labels || payload.classes || []
    let opNode
    if (task === 'classify') {
      opNode = {
        id: 'n2', op: 'yolo_cls',
        params: {
          aiModel: payload.modelId, expected: labels[0] || '',
          minConf: 0.5, draw: true
        },
        position: { x: 500, y: 210 }
      }
    } else if (task === 'pose') {
      opNode = {
        id: 'n2', op: 'yolo_pose',
        params: {
          aiModel: payload.modelId, conf: 0.25, iou: 0.45,
          imgsz: payload.imgsz || 448, maxCount: 20, classFilter: '',
          kptConf: 0.5, draw: true
        },
        position: { x: 500, y: 210 }
      }
    } else if (task === 'obb') {
      opNode = {
        id: 'n2', op: 'yolo_obb',
        params: {
          aiModel: payload.modelId, conf: 0.25, iou: 0.45,
          imgsz: payload.imgsz || 448, maxCount: 50, classFilter: '',
          draw: true
        },
        position: { x: 500, y: 210 }
      }
    } else if (task === 'segment') {
      opNode = {
        id: 'n2', op: 'yolo_seg',
        params: {
          aiModel: payload.modelId, conf: 0.25, iou: 0.45,
          imgsz: payload.imgsz || 448, maxCount: 20, classFilter: '',
          maskThresh: 0.5, minArea: 0, draw: true
        },
        position: { x: 500, y: 210 }
      }
    } else {
      opNode = {
        id: 'n2', op: 'yolo_detect',
        params: {
          aiModel: payload.modelId, conf: 0.25, iou: 0.45,
          imgsz: payload.imgsz || 448, maxCount: 50, classFilter: '',
          draw: true, drawCenter: false
        },
        position: { x: 500, y: 210 }
      }
    }
    const kind = taskMeta(task).tag
    const graph = {
      nodes: [
        { id: 's1', type: 'source', name: fname, position: { x: 60, y: 268 } },
        opNode
      ],
      edges: [{ source: 's1', target: 'n2', type: 'default' }]
    }
    saveScheme(true)
    const baseName = payload.modelName || 'YOLO'
    const name = `${baseName} ${kind}方案 ${schemes.value.filter(s => s.name.startsWith(baseName)).length + 1}`
    const s = { id: newId(), name, graph, updatedAt: Date.now() }
    schemes.value.push(s)
    activeId.value = s.id
    persist()
    workspaceMode.value = 'flow'
    await nextTick()
    canvasApi.loadGraph(graph)
    ElMessage.success(`已创建方案「${name}」并加载新模型`)
  } catch (err) {
    ElMessage.error('创建方案失败: ' + err.message)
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
    ElMessage.error('样本库加载失败: ' + err.message)
  }
  refreshDemoModels()
  refreshDemoCatalog()
  window.addEventListener('vn:models-changed', refreshDemoModels)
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
  window.removeEventListener('vn:models-changed', refreshDemoModels)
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
      <el-radio-group v-model="workspaceMode" size="small" class="workspace-mode">
        <el-radio-button value="flow">方案</el-radio-button>
        <el-radio-button value="dataset">标注训练</el-radio-button>
      </el-radio-group>
      <span class="tb-sep"></span>

      <div class="scheme-bar" v-show="workspaceMode === 'flow'">
        <el-tooltip content="选择匹配类型，自动生成示例方案（可编辑、可删除，删除后可重新生成）" placement="bottom" :show-after="400">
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
        v-show="workspaceMode === 'flow'"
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
      <OpPalette v-show="workspaceMode === 'flow'" />
      <FlowCanvas v-show="workspaceMode === 'flow'" />
      <aside class="right" v-show="workspaceMode === 'flow'" :class="{ pinned: pinnedRight }">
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
      <DatasetWorkspace ref="dsWorkspaceRef" v-if="workspaceMode === 'dataset'" @use-model="onUseTrainedModel" />
    </div>

    <VideoBar v-show="workspaceMode === 'flow'" />

    <footer class="statusbar" v-show="workspaceMode === 'flow'">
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

    <el-dialog v-model="demoDialog" title="生成示例方案" width="780px" align-center>
      <p class="demo-tip">五种 YOLO 训练类型各配 5 个示例，训练数据集与测试样本由软件自动生成；选择后按训练类型匹配模型（未就绪时先去「标注训练」训练）。方案均可编辑或删除，删除后再次生成即可恢复。</p>
      <div class="demo-two-pane">
        <div class="demo-types">
          <div
            v-for="g in demoTaskGroups"
            :key="g.task"
            class="demo-type-item"
            :class="{ on: demoType === g.task }"
            @click="demoType = g.task"
          >
            <div class="demo-type-head">
              <span class="demo-type-name" :class="'t-' + g.task">{{ g.label }}</span>
              <code>{{ g.task }}</code>
            </div>
            <div class="demo-type-sub">
              <span class="demo-dot" :class="demoTypeDatasetReady(g.task) ? 'ok' : 'warn'"></span>
              <span>{{ demoTypeDatasetText(g.task) }}</span>
              <span class="demo-dot" :class="demoTypeModelReady(g.task) ? 'ok' : 'warn'"></span>
              <span>{{ demoTypeModelReady(g.task) ? '模型就绪' : '模型待训练' }}</span>
            </div>
          </div>
          <div class="demo-type-item demo-classic-entry" :class="{ on: demoType === 'classic' }" @click="demoType = 'classic'">
            <div class="demo-type-head">
              <span class="demo-type-name t-classic">传统 / 视频示例</span>
            </div>
            <div class="demo-type-sub"><span>模板匹配 · 定位测量 · 读码 · 视频</span></div>
          </div>
        </div>
        <div class="demo-items">
          <template v-if="demoType !== 'classic'">
            <el-radio-group v-model="demoChoice" class="demo-items-grid">
              <el-radio
                v-for="d in demoTypeItems"
                :key="d.key"
                :value="d.key"
                border
                class="demo-card"
                :class="{ 'model-missing': !findDemoModel(d) }"
              >
                <div class="demo-card-hd">
                  <span class="demo-name">{{ d.name }}</span>
                  <span class="demo-chip" :class="findDemoModel(d) ? 'ok' : 'warn'">
                    {{ findDemoModel(d) ? '模型就绪' : '模型待训练' }}
                  </span>
                </div>
                <div class="demo-card-sub">
                  <span class="demo-desc">{{ d.desc }}</span>
                </div>
                <div class="demo-card-chips">
                  <span v-for="c in (d.chips || [])" :key="c" class="demo-feat">{{ c }}</span>
                </div>
              </el-radio>
            </el-radio-group>
            <div v-if="!demoTypeDatasetReady(demoType)" class="demo-dataset-tip">
              示例数据集{{ demoTypeDatasetText(demoType) }}：生成时会自动补齐；模型需先到「标注训练」训练
            </div>
          </template>
          <template v-else>
            <div class="demo-section-hd demo-section-hd-top">
              <span class="demo-section-title">传统视觉示例</span>
              <span class="demo-section-sub">模板匹配 / 定位测量 / 识别读码 / 图像质量</span>
            </div>
            <el-radio-group v-model="demoChoice" class="demo-classic-grid">
              <el-radio v-for="d in demoClassic" :key="d.key" :value="d.key" border>
                <span class="demo-name">{{ d.name }}</span>
                <code>{{ d.op }}</code>
              </el-radio>
            </el-radio-group>
            <div class="demo-section-hd">
              <span class="demo-section-title">视频示例</span>
              <span class="demo-section-sub">生成约 4 秒 · 实时进度</span>
            </div>
            <el-radio-group v-model="demoChoice" class="demo-classic-grid">
              <el-radio v-for="d in demoVideos" :key="d.key" :value="d.key" border>
                <span class="demo-name">{{ d.name }}</span>
                <code>{{ d.op }}</code>
              </el-radio>
            </el-radio-group>
          </template>
        </div>
      </div>
      <template #footer>
        <div class="demo-footer">
          <span class="demo-footer-hint">
            <template v-if="demoSelected && demoSelected.task">
              <template v-if="demoMissingModel">所选示例需要「{{ demoTaskLabel(demoSelected) }}」模型，尚未训练</template>
              <template v-else>将使用「{{ demoTaskLabel(demoSelected) }}」模型：{{ demoSelectedModel.name || demoSelectedModel.id }}</template>
            </template>
          </span>
          <el-button v-if="demoMissingModel" type="warning" plain @click="goTrainForDemo">去标注训练</el-button>
          <el-button @click="demoDialog = false">取消</el-button>
          <el-button type="primary" :loading="demoLoading" :disabled="demoMissingModel" @click="confirmDemo">生成</el-button>
        </div>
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
