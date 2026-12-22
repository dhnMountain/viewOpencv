<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { state, nodes } from '../store'
import { iconOf } from '../opIcons'
import { Camera, Delete, ArrowRight } from '@element-plus/icons-vue'
import { api } from '../api'
import ContourTrainDialog from './ContourTrainDialog.vue'

const node = computed(() => nodes.value.find(n => n.id === state.selectedId) || null)
const defs = computed(() => (node.value ? node.value.data.defs || [] : []))
const isSource = computed(() => !!node.value && node.value.type === 'source')
const nodeIcon = computed(() =>
  isSource.value ? Camera : iconOf(node.value && node.value.data.op, node.value && node.value.data.category)
)

const srcMeta = computed(() => {
  const s = state.source || {}
  if (!s.type || s.type === 'none') return ''
  const kind = s.type === 'video' ? '视频' : '图片'
  const base = `${kind} · ${s.width}×${s.height}`
  if (s.type === 'video') return `${base} · ${s.frameCount || 0} 帧 · ${Math.round(s.fps || 0)}fps`
  return `${base} · ${s.channels || 3} 通道`
})

// 轮廓匹配按 VisionMaster 的信息结构收口：一个特征模型 + 一个搜索区。
// 模板掩膜/搜索区掩膜属于兼容旧方案的资产，只在节点已引用时出现在折叠组里。
const CONTOUR_LEGACY_KEYS = new Set(['mask', 'roiMask'])
// 共用轮廓匹配内核的节点：统一显示特征模型、搜索区和训练入口。
const MATCH_MODEL_OPS = new Set(['contour_match', 'feature_match', 'target_locate', 'fast_match', 'high_precision_match'])
const ROI_TOOL_OPS = new Set(['gray_area', 'color_area', 'gray_compare', 'color_presence', 'blob_count', 'color_sequence', 'parallel_line_measure'])
const LINE_SOURCE_OPS = new Set(['fit_line', 'hough_lines'])
const CIRCLE_SOURCE_OPS = new Set(['hough_circles', 'min_circle'])
const POINT_SOURCE_OPS = new Set([
  'blob_count', 'min_area_rect', 'min_circle', 'hough_circles',
  'contour_match', 'fast_match', 'high_precision_match', 'template_match',
  'shape_match', 'feature_presence'
])
const ROI_PERCENT_KEYS = new Set(['roiX', 'roiY', 'roiW', 'roiH'])

const groups = computed(() => {
  if (!node.value || isSource.value) return []
  const isContour = MATCH_MODEL_OPS.has(node.value.data.op)
  // 已用画布图形 ROI 时，百分比 ROI 参数不再生效，隐藏避免误解
  let hasGraphicRois = false
  if (ROI_TOOL_OPS.has(node.value.data.op)) {
    try {
      hasGraphicRois = JSON.parse(node.value.data.params.rois || '[]').length > 0
    } catch (e) { hasGraphicRois = false }
  }
  const useParam = p => p.type !== 'asset' && p.key !== 'model' && !p.hidden &&
    !(hasGraphicRois && ROI_PERCENT_KEYS.has(p.key))
  // model 由“特征模型”区专门渲染，不放进通用参数组
  const assets = defs.value.filter(p =>
    p.type === 'asset' && !p.hidden &&
    !(isContour && (p.key === 'asset' || CONTOUR_LEGACY_KEYS.has(p.key))))
  const primary = defs.value.filter(p => useParam(p) && p.primary)
  const advanced = defs.value.filter(p => useParam(p) && !p.primary)
  const out = []
  if (!isContour && assets.length)
    out.push({ key: 'assets', title: '模板与资产', items: assets, collapsible: false })
  if (primary.length)
    out.push({ key: 'primary', title: isContour ? '匹配参数' : '常用参数', items: primary, collapsible: false })
  if (advanced.length)
    out.push({ key: 'advanced', title: '高级参数', items: advanced, collapsible: true })
  if (isContour) {
    const legacy = defs.value
      .filter(p => CONTOUR_LEGACY_KEYS.has(p.key) && node.value.data.params[p.key])
      .map(p => ({ ...p, label: p.key === 'mask' ? '模板掩膜（兼容）' : '搜索区掩膜（兼容）' }))
    if (legacy.length)
      out.push({ key: 'legacy', title: '兼容旧方案', items: legacy, collapsible: true })
  }
  return out
})

const isRoiTool = computed(() => !!node.value && ROI_TOOL_OPS.has(node.value.data.op))
const toolRois = computed(() => {
  if (!isRoiTool.value) return []
  try {
    const a = JSON.parse(node.value.data.params.rois || '[]')
    return Array.isArray(a) ? a : []
  } catch (e) {
    return []
  }
})
const toolRoiCount = computed(() => toolRois.value.filter(r => !r.exclude).length)
const toolMaskCount = computed(() => toolRois.value.filter(r => r.exclude).length)
const contourShapes = computed(() => {
  if (!node.value) return []
  const op = node.value.data.op
  if (MATCH_MODEL_OPS.has(op)) {
    try {
      const a = JSON.parse(node.value.data.params.roiShapes || '[]')
      return Array.isArray(a) ? a : []
    } catch (e) { return [] }
  }
  if (ROI_TOOL_OPS.has(op)) {
    try {
      const a = JSON.parse(node.value.data.params.rois || '[]')
      return Array.isArray(a) ? a : []
    } catch (e) { return [] }
  }
  return []
})
function addToolRoi() {
  if (state.locked || !node.value) return
  state.editingRoi = false
  state.roiSelected = -1
  state.cropNodeId = node.value.id
  state.cropMode = 'roi-rect'
  state.cropping = true
  state.previewRequest++
  ElMessage.info('在右侧预览图上拖拽矩形 ROI；可连续添加多个')
}
function addToolMask() {
  if (state.locked || !node.value) return
  state.editingRoi = false
  state.roiSelected = -1
  state.cropNodeId = node.value.id
  state.cropMode = 'mask-rect'
  state.cropping = true
  state.previewRequest++
  ElMessage.info('在右侧预览图上拖拽屏蔽区；屏蔽区会从所有 ROI 中排除')
}
function clearToolRois() {
  if (state.locked || !node.value) return
  node.value.data.onParam({ rois: '' })
  state.editingRoi = false
  state.roiSelected = -1
  ElMessage.success('已清除图形 ROI')
}
const roiSummary = computed(() => {
  if (!node.value || !MATCH_MODEL_OPS.has(node.value.data.op)) return ''
  const shapes = contourShapes.value
  if (shapes.length) {
    const counts = shapes.reduce((m, s) => {
      const k = s.type === 'rect' ? '矩形' : s.type === 'circle' ? '圆形' : '多边形'
      m[k] = (m[k] || 0) + 1
      return m
    }, {})
    return Object.entries(counts).map(([k, n]) => `${k}×${n}`).join(' + ')
  }
  const p = node.value.data.params
  if ((p.searchMode || 'roi') === 'full') return '全图'
  const x = Number(p.roiX ?? 0), y = Number(p.roiY ?? 0)
  const w = Number(p.roiW ?? 100), h = Number(p.roiH ?? 100)
  if (x <= 0 && y <= 0 && w >= 100 && h >= 100) return '全图'
  return `矩形 ${w}% × ${h}%`
})

// 资产下拉按参数声明的角色过滤：模板 / 模板掩膜 / 搜索区掩膜
function assetOptions(p) {
  const kind = p.assetKind || ''
  return (state.templates || []).filter(t => !kind || (t.kind || 'template') === kind)
}
function assetPlaceholder(p) {
  if (p.assetKind === 'mask') return '选择掩膜'
  if (p.assetKind === 'roiMask') return '选择搜索区'
  return '选择模板'
}
function assetListValue(p) {
  return String(node.value.data.params[p.key] || '')
    .split(',').map(s => s.trim()).filter(Boolean)
}
function setAssetList(p, ids) {
  set(p.key, (ids || []).join(','))
}
const templateOptions = computed(() =>
  (state.templates || []).filter(t => (t.kind || 'template') === 'template'))
// 条件判定的数据源下拉：列出画布上除自身外的算子节点
const conditionSources = computed(() => {
  if (!node.value || node.value.data.op !== 'condition') return []
  return nodes.value
    .filter(n => n.id !== node.value.id && n.type !== 'source')
    .map(n => ({ id: n.id, title: n.data.title || n.data.op }))
})

// 位姿来源下拉：位置修正 / 标定转换读取上游定位结果，只列会写位姿总线的算子。
const POSE_SOURCE_OPS = new Set([
  'contour_match', 'feature_match', 'target_locate', 'angle_locate',
  'fast_match', 'high_precision_match', 'multi_contour_match', 'shape_match'
])
const poseSources = computed(() => {
  if (!node.value) return []
  // 机器人输出既接受像素位姿，也接受标定转换后的世界位姿；
  // 位置修正只接受像素位姿，不能选 calib_transform。
  const allowed = new Set(POSE_SOURCE_OPS)
  if (node.value.data.op === 'robot_output') allowed.add('calib_transform')
  return nodes.value
    .filter(n => n.id !== node.value.id && n.type !== 'source' &&
                 allowed.has(n.data.op))
    .map(n => ({ id: n.id, title: n.data.title || n.data.op }))
})
const gateSources = computed(() => {
  if (!node.value || node.value.data.op !== 'robot_output') return []
  return nodes.value
    .filter(n => n.id !== node.value.id && n.type !== 'source' &&
                 n.data.op === 'condition')
    .map(n => ({ id: n.id, title: n.data.title || n.data.op }))
})

// 几何测量的来源下拉：按字段前缀区分直线/圆/点，并按算子能力过滤。
function geometrySourceKind(p) {
  if (!p || !p.key) return ''
  if (p.key.startsWith('lineSource')) return 'line'
  if (p.key.startsWith('circleSource')) return 'circle'
  if (p.key.startsWith('pointSource')) return 'point'
  return ''
}
function isGeometrySourceField(p) {
  return !!node.value && !!geometrySourceKind(p)
}
function geometrySources(kind) {
  if (!node.value) return []
  const allowed = kind === 'line' ? LINE_SOURCE_OPS
    : kind === 'circle' ? CIRCLE_SOURCE_OPS : POINT_SOURCE_OPS
  return nodes.value
    .filter(n => n.id !== node.value.id && n.type !== 'source' &&
                 allowed.has(n.data.op))
    .map(n => ({ id: n.id, title: n.data.title || n.data.op }))
}

const contourModels = ref([])
const modelFile = ref(null)
const assetModels = computed(() => {
  const asset = (node.value && node.value.data.params && node.value.data.params.asset) || ''
  return contourModels.value.filter(m => !asset || m.assetId === asset)
})
const selectedModel = computed(() =>
  contourModels.value.find(m => m.id === (node.value && node.value.data.params.model)) || null
)
async function loadModels() {
  try {
    contourModels.value = await api.get('/api/contour/models')
  } catch (e) {
    contourModels.value = []
  }
}

/* ---------- YOLO 模型库 ---------- */
const aiModels = ref([])
const aiModelInput = ref(null)
const AI_TASK_BY_OP = { yolo_detect: 'detect', yolo_cls: 'classify', yolo_seg: 'segment', yolo_pose: 'pose', yolo_obb: 'obb' }
const aiTask = computed(() =>
  AI_TASK_BY_OP[(node.value && node.value.data.op) || ''] || 'detect')
// 模型下拉只展示与当前算子任务一致的模型（检测/分类/分割）
const aiModelOptions = computed(() =>
  aiModels.value.filter(m => (m.task || 'detect') === aiTask.value))
const selectedAiModel = computed(() =>
  aiModels.value.find(m => m.id === (node.value && node.value.data.params.aiModel)) || null
)
async function loadAiModels() {
  try {
    aiModels.value = await api.get('/api/ai/models')
  } catch (e) {
    aiModels.value = []
  }
}
function pickAiModel() { aiModelInput.value && aiModelInput.value.click() }
async function onAiModelFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f || !node.value) return
  let classes = ''
  try {
    const { value } = await ElMessageBox.prompt(
      '类别名（逗号分隔；留空则按模型输出自动命名 class0、class1…）',
      '上传 YOLO 模型',
      { inputPlaceholder: 'scratch, crack, missing', confirmButtonText: '上传', cancelButtonText: '取消' }
    )
    classes = (value || '').trim()
  } catch (e) { return }
  try {
    const task = aiTask.value
    const q = new URLSearchParams({ name: f.name.replace(/\.onnx$/i, ''), classes, task })
    const res = await api.upload(`/api/ai/models?${q}`, f)
    await loadAiModels()
    if (res && res.id) set('aiModel', res.id)
    ElMessage.success(`模型「${f.name}」已上传并选用`)
  } catch (err) {
    ElMessage.error('模型上传失败: ' + (err.message || err))
  }
}
function onModelsChanged() { loadModels() }
function onAiModelsChanged() { loadAiModels() }
onMounted(() => {
  loadModels()
  loadAiModels()
  window.addEventListener('vn:models-changed', onModelsChanged)
  window.addEventListener('vn:ai-models-changed', onAiModelsChanged)
})
onBeforeUnmount(() => {
  window.removeEventListener('vn:models-changed', onModelsChanged)
  window.removeEventListener('vn:ai-models-changed', onAiModelsChanged)
})
watch(() => node.value && node.value.id, () => {
  if (node.value && MATCH_MODEL_OPS.has(node.value.data.op)) loadModels()
  if (node.value && ['yolo_detect', 'yolo_cls', 'yolo_seg', 'yolo_pose', 'yolo_obb'].includes(node.value.data.op)) loadAiModels()
})
function selectModel(v) {
  if (state.locked || !node.value) return
  const rev = Number(node.value.data.params.modelRev || 0) + 1
  node.value.data.onParam({ model: v || '', modelRev: rev })
}
function selectModelId(id) {
  if (state.locked || !node.value) return
  const rev = Number(node.value.data.params.modelRev || 0) + 1
  node.value.data.onParam({ model: id || '', modelRev: rev })
}
async function deleteModel() {
  const id = node.value && node.value.data.params.model
  if (!id || state.locked) return
  try {
    await ElMessageBox.confirm('删除当前训练模型？节点会回退到按训练参数自动建模。', '删除模型', {
      type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消'
    })
  } catch (e) { return }
  try {
    await api.del(`/api/contour/models/${encodeURIComponent(id)}`)
    selectModelId('')
    await loadModels()
    ElMessage.success('模型已删除')
  } catch (e) {
    ElMessage.error(e.message)
  }
}
async function renameModel() {
  const m = selectedModel.value
  if (!m || state.locked) return
  try {
    const { value } = await ElMessageBox.prompt('模型名称', '重命名模型', {
      inputValue: m.name, confirmButtonText: '保存', cancelButtonText: '取消'
    })
    if (!value) return
    await api.patch(`/api/contour/models/${encodeURIComponent(m.id)}`, { name: value })
    await loadModels()
    ElMessage.success('模型已重命名')
  } catch (e) {
    if (e !== 'cancel' && e && e.message) ElMessage.error(e.message)
  }
}
async function exportModel() {
  const m = selectedModel.value
  if (!m) return
  try {
    const data = await api.get(`/api/contour/models/${encodeURIComponent(m.id)}`)
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${m.name || m.id}.json`
    a.click()
    URL.revokeObjectURL(a.href)
  } catch (e) {
    ElMessage.error(e.message)
  }
}
function triggerImport() { modelFile.value && modelFile.value.click() }
async function onImportFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f || !node.value) return
  try {
    const data = JSON.parse(await f.text())
    const res = await api.post('/api/contour/models/import', data)
    await loadModels()
    selectModelId(res.id)
    ElMessage.success(`已导入模型「${res.name}」`)
  } catch (e) {
    ElMessage.error('导入失败: ' + e.message)
  }
}
async function duplicateModel() {
  const m = selectedModel.value
  if (!m || state.locked) return
  try {
    const data = await api.get(`/api/contour/models/${encodeURIComponent(m.id)}`)
    data.name = `${m.name} 副本`
    const res = await api.post('/api/contour/models/import', data)
    await loadModels()
    selectModelId(res.id)
    ElMessage.success('模型已复制')
  } catch (e) {
    ElMessage.error(e.message)
  }
}
function onTrained() {
  loadModels()
}
const showTrain = ref(false)
const open = ref({ advanced: false })
function isOpen(g) {
  if (!g.collapsible) return true
  // 没有“常用参数”的算子不能把唯一一组参数默认藏起来
  if (!groups.value.some(x => x.key === 'primary')) return true
  return !!open.value[g.key]
}
function toggleGroup(g) { if (g.collapsible) open.value[g.key] = !open.value[g.key] }

const stats = computed(() => (node.value && node.value.data.outStats) || null)
const hitState = computed(() => {
  const s = stats.value
  if (!s) return 'idle'
  if (s.error) return 'error'
  if (s.hit === true) return 'hit'
  if (s.hit === false) return 'miss'
  return 'run'
})
const badgeText = computed(() => {
  const s = stats.value
  if (s && s.judgeEnabled) return s.ok ? 'OK' : 'NG'
  return { idle: '待运行', run: '完成', hit: '命中', miss: '未命中', error: '错误'
  }[hitState.value]
})

const LABELS = {
  count: '目标数', best: '最高分', topScore: '最高候选分', inliers: '内点数',
  matched: '匹配点数', total: '模板点数', coverage: '覆盖率', inlierRatio: '内点率',
  hitRatio: '覆盖率', score: '分数', psnr: 'PSNR', ssim: 'SSIM', hamming: '汉明距离',
  diffRatio: '差异占比', diffPixels: '差异点数', diffRegions: '差异区域数',
  diffMode: '差异模式', diffLow: '过暗阈值', diffHigh: '过亮阈值',
  minDiffArea: '最小差异面积', diffOpenSize: '差异去噪核',
  edgePixels: '边缘像素', whitePixels: '白色像素', maxArea: '最大面积',
  levels: '金字塔层', timedOut: '超时', timeout: '超时', kpt1: '模板特征点', kpt2: '图像特征点',
  threshold: '最小匹配分数', alpha: '系数', mean: '均值', std: '标准差',
  modelPoints: '模型点数', modelLoaded: '模型已加载', tplW: '模板宽', tplH: '模板高',
  points: '特征点数', saved: '已保存', storeKey: '模型编号',
  mmPerPixel: '像素尺寸 mm/px', minCoverage: '最小覆盖率',
  outWidth: '输出宽', outHeight: '输出高', poseNode: '位姿来源',
  layout: '布局', tiles: '拼接目标数', modelId: '模型编号',
  calibApplied: '标定已应用', calibError: '标定错误',
  xU: '去畸变 X', yU: '去畸变 Y', index: '目标序号',
  searchMs: '粗搜耗时 ms', refineMs: '精修耗时 ms',
  nmsMs: 'NMS 耗时 ms', oclUsed: 'OpenCL 粗搜',
  value: '判定值', reason: '判定条件', source: '数据源', field: '字段',
  op: '判定方式', ok: '结果',
  judgeValue: '判定值', judgeReason: '判定条件', judgeField: '判定字段',
  judgeOp: '判定方式', judgeLow: '判定下限', judgeHigh: '判定上限',
  judgeEnabled: '判定启用', expectedCount: '期望个数', expectedText: '期望文本',
  textMatch: '文本比较',
  widthPx: '宽度 px', widthMM: '宽度 mm', edgeScore: '边缘分数',
  pitchMeanMM: '节距均值 mm', pitchMinMM: '节距最小 mm', pitchMaxMM: '节距最大 mm',
  pitchRangeMM: '节距极差 mm', widthMeanMM: '宽度均值 mm', gapMeanMM: '间隙均值 mm',
  pitchMeanPx: '节距均值 px', pitchRangePx: '节距极差 px',
  countOk: '数量判定', sequence: '实际序列', expected: '期望序列',
  match: '序列一致', firstMismatch: '首个错位', mismatchCount: '错位数量',
  missingCount: '缺失数量', extraCount: '多余数量', detectedCount: '检出线芯数',
  orientation: '排序方向', confidence: '置信度',
  distancePx: '距离 px', distanceMM: '距离 mm', minDistancePx: '最小距离 px',
  minDistanceMM: '最小距离 mm', absoluteDistancePx: '绝对距离 px',
  absoluteDistanceMM: '绝对距离 mm', angleDiff: '夹角 °', parallel: '平行',
  intersectionX: '交点 X', intersectionY: '交点 Y',
  parallelismPx: '平行度偏差 px', parallelismMM: '平行度偏差 mm',
  houghCount: '候选直线数', pairCandidateCount: '平行线候选数',
  centerDistancePx: '圆心距 px', centerDistanceMM: '圆心距 mm',
  edgeGapPx: '边缘间隙 px', edgeGapMM: '边缘间隙 mm',
  radiusDiffPx: '半径差 px', radiusDiffMM: '半径差 mm',
  radius: '半径 px', diameter: '直径 px', radiusMM: '半径 mm', diameterMM: '直径 mm',
  dx: 'ΔX px', dy: 'ΔY px', dxMM: 'ΔX mm', dyMM: 'ΔY mm',
  side: '直线侧别', intersect: '相交',
  arrayCount: '卡尺数量', caliperAngle: '卡尺角度 °',
  spanPx: '跨度 px', spanMM: '跨度 mm',
  colorCounts: '分色计数', unknownCount: '未知颜色数',
  colorMode: '颜色模式', colorPreset: '颜色预设',
  colorFilter: '颜色过滤', judgeColor: '判定颜色',
  model: '模型', classes: '类别计数', class: '分类', expected: '期望类别',
  area: '面积 px²', areaRatio: '面积占比', maxAreaRatio: '最大面积占比', totalArea: '总面积 px²',
  angle: '角度 °', kpts: '关键点', kptNames: '关键点名称',
  ccx: '质心 X', ccy: '质心 Y',
  cx: '中心 X', cy: '中心 Y', x: '左上 X', y: '左上 Y',
  rotW: '旋转框长边', rotH: '旋转框短边', angleCount: '角度有效数', angleValid: '角度有效'
}
const ORDER = ['count', 'best', 'judgeValue', 'judgeReason', 'topScore', 'matched', 'total', 'coverage',
  'widthMM', 'pitchMeanMM', 'pitchRangeMM', 'sequence', 'expected', 'match',
  'firstMismatch', 'mismatchCount', 'missingCount', 'extraCount', 'countOk',
  'distanceMM', 'angleDiff', 'parallelismMM', 'minDistanceMM',
  'centerDistanceMM', 'edgeGapMM', 'radiusDiffMM', 'radiusMM', 'diameterMM',
  'colorCounts', 'unknownCount', 'diffPixels', 'diffRatio', 'diffRegions',
  'searchMs', 'refineMs', 'nmsMs', 'oclUsed',
  'inliers', 'hitRatio', 'inlierRatio', 'score', 'psnr', 'ssim', 'hamming',
  'edgePixels', 'whitePixels', 'maxArea', 'levels', 'modelPoints', 'modelLoaded',
  'timedOut']
const resultRows = computed(() => {
  const s = stats.value
  if (!s || typeof s !== 'object') return []
  const keys = Object.keys(s).filter(k =>
    (typeof s[k] !== 'object' || k === 'colorCounts' || k === 'classes') &&
    k !== 'hit' && k !== 'template' && k !== 'error'
  )
  keys.sort((a, b) => {
    const ia = ORDER.indexOf(a), ib = ORDER.indexOf(b)
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)
  })
  return keys.slice(0, 14).map(k => ({ key: k, label: LABELS[k] || k, value: fmtStat(s[k]) }))
})
const itemCount = computed(() => (stats.value && Array.isArray(stats.value.items) ? stats.value.items.length : 0))

function fmtStat(v) {
  if (v && typeof v === 'object') {
    return Object.entries(v).map(([k, n]) => `${k}:${n}`).join('  ')
  }
  if (typeof v === 'boolean') return v ? '是' : '否'
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v)
    return Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3)
  }
  return String(v)
}

function set(key, value) {
  if (state.locked) return   // 默认演示方案只读
  // el-input-number 清空时回传 null，直接发给后端会触发参数校验失败；
  // 忽略空值（保持原值），等用户输入有效数字再 PATCH
  if (node.value && value !== null && value !== undefined) {
    node.value.data.onParam({ [key]: value })
  }
}
function onDisable(v) {
  if (state.locked) return
  if (node.value) node.value.data.onDisable(v)
}
function resetParams() {
  if (state.locked || !node.value || isSource.value) return
  const patch = {}
  for (const d of defs.value) {
    if (d.type !== 'asset') patch[d.key] = d.default
  }
  node.value.data.onParam(patch)
}
function toggleRoiEdit() {
  if (state.locked || !node.value) return
  if (!contourShapes.value.length) {
    ElMessage.info('当前没有图形搜索区，请先绘制矩形/圆形/多边形')
    return
  }
  state.editingRoi = !state.editingRoi
  state.roiSelected = -1
  if (state.editingRoi) {
    ElMessage.info('拖拽图形移动；选中多边形后拖顶点可改形状；按 Delete 删除，Esc 退出')
  }
}
watch(() => node.value && node.value.id, () => {
  if (state.editingRoi) { state.editingRoi = false; state.roiSelected = -1 }
})

function pickRoiMode(mode) {
  if (state.locked || !node.value) return
  if (mode === 'clear') {
    node.value.data.onParam({
      roiShapes: '',
      roiMask: '',
      roiX: 0, roiY: 0, roiW: 100, roiH: 100,
      searchMode: 'full'
    })
    ElMessage.success('搜索区已清除')
    return
  }
  const sink = state.stats && state.stats.sink
  if (sink && sink !== node.value.id) {
    ElMessage.warning('当前预览是最终输出；搜索区按预览尺寸换算，若后续节点改变尺寸请核对')
  }
  state.editingRoi = false
  state.roiSelected = -1
  state.cropNodeId = node.value.id
  state.cropMode = `roi-${mode}`
  state.cropping = true
  state.previewRequest++
  if (mode === 'polygon') {
    ElMessage.info('依次点击顶点，双击/右键闭合；按 Esc 取消')
  } else {
    const label = mode === 'circle' ? '圆形' : '矩形'
    ElMessage.info(`在右侧预览图上拖拽绘制${label}搜索区；按 Esc 取消`)
  }
}
function remove() {
  if (state.locked) return
  if (node.value) node.value.data.onRemove()
}
</script>

<template>
  <div class="params">
    <!-- 统一头部：图标 + 名称 + 节点号 + 启用开关 + 重置 -->
    <div v-if="node" class="pp-hd">
      <span class="pp-ico"><el-icon><component :is="nodeIcon" /></el-icon></span>
      <div class="pp-name">
        <b>{{ isSource ? '数据源' : node.data.title }}</b>
        <span>#{{ node.id }}</span>
      </div>
      <el-switch
        v-if="!isSource"
        size="small"
        :model-value="!node.data.disabled"
        @update:model-value="v => onDisable(!v)"
      />
      <el-tooltip v-if="!isSource" content="恢复默认参数（保留模板资产）" placement="bottom" :show-after="300">
        <button class="pp-reset" @click="resetParams">重置</button>
      </el-tooltip>
    </div>

    <template v-if="node">
      <!-- 数据源节点 -->
      <template v-if="isSource">
        <div class="p-sec">
          <div class="p-sec-hd"><span class="p-sec-t">数据源信息</span></div>
          <div class="p-sec-body">
            <div class="field">
              <label>当前文件</label>
              <div class="src-info">{{ node.data.name || (state.source && state.source.name) || '未选择' }}</div>
            </div>
            <div v-if="srcMeta" class="field">
              <label>规格</label>
              <div class="src-info">{{ srcMeta }}</div>
            </div>
            <div class="field">
              <label>说明</label>
              <div class="src-info">
                在节点卡片上点击「选择文件」载入图片或视频。<br />
                数据源是纯前端节点，不参与算子链计算，只作为流水线入口。
              </div>
            </div>
          </div>
        </div>
        <el-button size="small" type="danger" plain class="danger" :icon="Delete" @click="remove">删除节点</el-button>
      </template>

      <!-- 算子节点：分组参数 + 结果 -->
      <template v-else>
        <div v-if="MATCH_MODEL_OPS.has(node.data.op)" class="p-sec">
          <div class="p-sec-hd">
            <span class="p-sec-t">特征模型</span>
            <span class="p-sec-n">{{ assetModels.length }}</span>
            <button class="p-mini" @click="loadModels">刷新</button>
          </div>
          <div class="p-sec-body">
            <div class="field">
              <label>参考模板</label>
              <el-select
                :model-value="node.data.params.asset"
                size="small"
                filterable
                :disabled="state.locked"
                placeholder="选择模板"
                @update:model-value="v => set('asset', v)"
              >
                <el-option
                  v-for="t in templateOptions"
                  :key="t.id"
                  :label="`${t.name}（${t.width}×${t.height}）`"
                  :value="t.id"
                />
              </el-select>
            </div>
            <div class="field">
              <label>当前模型</label>
              <el-select
                :model-value="node.data.params.model || ''"
                size="small"
                clearable
                :disabled="state.locked"
                placeholder="自动（按训练参数）"
                @update:model-value="selectModel"
              >
                <el-option label="自动（按训练参数）" value="" />
                <el-option
                  v-for="m in assetModels"
                  :key="m.id"
                  :label="`${m.name}（${m.points} 点）`"
                  :value="m.id"
                />
              </el-select>
            </div>
            <div v-if="selectedModel" class="p-model-head">
              <img :src="`/api/contour/models/${selectedModel.id}/thumb`" alt="" />
              <div>
                <b>{{ selectedModel.name }}</b>
                <span>{{ selectedModel.points }} 点 · {{ selectedModel.levels }} 层<span v-if="selectedModel.maskApplied"> · 含掩膜</span></span>
              </div>
            </div>
            <div class="p-model-actions">
              <el-button size="small" text :disabled="!selectedModel || state.locked" @click="renameModel">重命名</el-button>
              <el-button size="small" text :disabled="!selectedModel" @click="exportModel">导出</el-button>
              <el-button size="small" text :disabled="state.locked" @click="triggerImport">导入</el-button>
              <el-button size="small" text :disabled="!selectedModel || state.locked" @click="duplicateModel">复制</el-button>
              <el-button size="small" text type="danger" :disabled="!selectedModel || state.locked" @click="deleteModel">删除</el-button>
              <input ref="modelFile" type="file" accept=".json" style="display:none" @change="onImportFile" />
            </div>
            <el-button
              size="small"
              type="primary"
              style="width: 100%; margin-top: 4px"
              :disabled="state.locked"
              @click="showTrain = true"
            >
              训练 / 编辑特征模型（掩膜、匹配点）
            </el-button>
            <div class="p-model-hint">
              训练时画的掩膜、匹配点和训练参数会一起固化到模型；不选模型时按参考模板和训练参数自动建模。
            </div>
          </div>
        </div>

        <!-- 一个搜索区：图形 ROI 为主，矩形百分比/搜索模式留在高级参数里兼容 -->
        <div v-if="MATCH_MODEL_OPS.has(node.data.op)" class="p-sec">
          <div class="p-sec-hd">
            <span class="p-sec-t">搜索区</span>
            <span class="p-sec-n">{{ contourShapes.length ? contourShapes.length + ' 个图形' : '矩形/全图' }}</span>
          </div>
          <div class="p-sec-body">
            <div class="field">
              <label>当前范围</label>
              <div class="p-roi-row">
                <el-dropdown trigger="click" @command="pickRoiMode">
                  <button class="pp-roi">绘制搜索区 ▾</button>
                  <template #dropdown>
                    <el-dropdown-menu>
                      <el-dropdown-item command="rect">矩形搜索区</el-dropdown-item>
                      <el-dropdown-item command="circle">圆形搜索区</el-dropdown-item>
                      <el-dropdown-item command="polygon">多边形搜索区</el-dropdown-item>
                      <el-dropdown-item command="clear" divided>清除搜索区</el-dropdown-item>
                    </el-dropdown-menu>
                  </template>
                </el-dropdown>
                <button v-if="contourShapes.length" class="pp-roi" @click="toggleRoiEdit">
                  {{ state.editingRoi ? '完成编辑' : '编辑搜索区' }}
                </button>
                <span class="p-roi-summary">{{ roiSummary }}</span>
              </div>
              <div class="p-model-hint">
                图形搜索区直接在右侧预览上画；设置后忽略矩形百分比。搜索区属于节点配置，不写进模型。
                <template v-if="state.editingRoi"><br />编辑中：拖拽图形移动，拖多边形顶点改形状，Delete 删除，Esc 退出。</template>
              </div>
            </div>
          </div>
        </div>

        <!-- 测量/检测工具的 ROI：多矩形逐个输出 -->
        <div v-if="isRoiTool" class="p-sec">
          <div class="p-sec-hd">
            <span class="p-sec-t">ROI / 屏蔽区</span>
            <span class="p-sec-n">{{ toolRoiCount }} ROI<span v-if="toolMaskCount"> · {{ toolMaskCount }} 屏蔽</span></span>
          </div>
          <div class="p-sec-body">
            <div class="p-roi-row">
              <button class="pp-roi" @click="addToolRoi">添加矩形 ROI</button>
              <button class="pp-roi" @click="addToolMask">添加屏蔽区</button>
              <button v-if="toolRois.length" class="pp-roi" @click="toggleRoiEdit">
                {{ state.editingRoi ? '完成编辑' : '编辑 ROI/屏蔽区' }}
              </button>
              <button v-if="toolRois.length" class="pp-roi" @click="clearToolRois">清除全部</button>
            </div>
            <div class="p-model-hint">
              多个 ROI 逐个输出；屏蔽区从所有 ROI 中排除（红色虚线）。未添加图形 ROI 时，使用高级参数里的矩形百分比 ROI。
            </div>
          </div>
        </div>

        <div v-for="g in groups" :key="g.key" class="p-sec">
          <div
            class="p-sec-hd"
            :class="{ clickable: g.collapsible }"
            @click="toggleGroup(g)"
          >
            <span class="p-sec-t">{{ g.title }}</span>
            <span class="p-sec-n">{{ g.items.length }}</span>
            <el-icon v-if="g.collapsible" class="p-sec-chev" :class="{ open: isOpen(g) }">
              <ArrowRight />
            </el-icon>
          </div>
          <div v-show="isOpen(g)" class="p-sec-body">
            <div v-for="p in g.items" :key="p.key" class="field">
              <label>{{ p.label }}</label>

              <el-select
                v-if="node.data.op === 'condition' && p.key === 'source'"
                size="small"
                :model-value="node.data.params[p.key] || ''"
                placeholder="上一节点"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option label="上一节点" value="" />
                <el-option
                  v-for="s in conditionSources"
                  :key="s.id"
                  :label="`${s.id} · ${s.title}`"
                  :value="s.id"
                />
              </el-select>

              <el-select
                v-else-if="p.key === 'poseSource'"
                size="small"
                :model-value="node.data.params[p.key] || ''"
                placeholder="最近写入位姿的节点"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option label="最近写入位姿的节点" value="" />
                <el-option
                  v-for="s in poseSources"
                  :key="s.id"
                  :label="`${s.id} · ${s.title}`"
                  :value="s.id"
                />
              </el-select>

              <el-select
                v-else-if="p.key === 'gateSource'"
                size="small"
                :model-value="node.data.params[p.key] || ''"
                placeholder="不启用判定门控"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option label="不启用判定门控" value="" />
                <el-option
                  v-for="s in gateSources"
                  :key="s.id"
                  :label="`${s.id} · ${s.title}`"
                  :value="s.id"
                />
              </el-select>

              <el-select
                v-else-if="isGeometrySourceField(p)"
                size="small"
                :model-value="node.data.params[p.key] || ''"
                :placeholder="geometrySourceKind(p) === 'line' ? '选择直线来源节点'
                  : geometrySourceKind(p) === 'circle' ? '选择圆来源节点' : '选择点来源节点'"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option label="请选择来源节点" value="" />
                <el-option
                  v-for="s in geometrySources(geometrySourceKind(p))"
                  :key="s.id"
                  :label="`${s.id} · ${s.title}`"
                  :value="s.id"
                />
              </el-select>

              <el-select
                v-else-if="p.type === 'model'"
                size="small"
                :model-value="node.data.params[p.key] || ''"
                placeholder="选择 YOLO 模型"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option
                  v-for="m in aiModelOptions"
                  :key="m.id"
                  :label="`${m.name}（${m.classCount || 0} 类）`"
                  :value="m.id"
                />
              </el-select>
              <el-select
                v-else-if="p.type === 'assetList'"
                size="small"
                multiple
                collapse-tags
                collapse-tags-tooltip
                :model-value="assetListValue(p)"
                placeholder="选择一个或多个模板"
                @update:model-value="v => setAssetList(p, v)"
              >
                <el-option
                  v-for="t in assetOptions(p)"
                  :key="t.id"
                  :label="`${t.name}（${t.width}×${t.height}）`"
                  :value="t.id"
                />
              </el-select>
              <el-select
                v-else-if="p.type === 'asset'"
                size="small"
                :model-value="node.data.params[p.key]"
                :placeholder="assetPlaceholder(p)"
                :disabled="state.locked || (p.key === 'mask' && !!node.data.params.model)"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option
                  v-for="t in assetOptions(p)"
                  :key="t.id"
                  :label="`${t.name}（${t.width}×${t.height}）`"
                  :value="t.id"
                />
              </el-select>
              <el-select
                v-else-if="p.type === 'enum'"
                size="small"
                :model-value="node.data.params[p.key]"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option v-for="o in p.options" :key="o" :label="o" :value="o" />
              </el-select>

              <el-switch
                v-else-if="p.type === 'bool'"
                size="small"
                :model-value="!!node.data.params[p.key]"
                @update:model-value="v => set(p.key, v)"
              />

              <el-input-number
                v-else-if="p.type === 'int' || p.type === 'float'"
                size="small"
                :model-value="Number(node.data.params[p.key])"
                :min="p.min"
                :max="p.max"
                :step="p.step"
                controls-position="right"
                @update:model-value="v => set(p.key, v)"
              />

              <el-input
                v-else
                size="small"
                :model-value="node.data.params[p.key]"
                @update:model-value="v => set(p.key, v)"
              />
              <div v-if="p.key === 'mask' && node.data.params.model" class="p-model-hint">
                当前使用命名模型，模板掩膜已固化；切回「自动（按训练参数）」后可调整。
              </div>
              <div v-else-if="p.type === 'asset' && !assetOptions(p).length" class="p-model-hint">
                还没有{{ p.assetKind === 'mask' ? '掩膜' : '模板' }}资产，可到左侧「样本库」上传或新建。
              </div>
              <div v-if="p.type === 'model'" class="p-model-hint p-ai-model">
                <span v-if="selectedAiModel">
                  {{ selectedAiModel.name }} · {{ selectedAiModel.classCount || 0 }} 类 · 输入 {{ selectedAiModel.imgsz }}
                </span>
                <span v-else>还没有 YOLO 模型：上传 ONNX，或运行 python tools/train_industrial_yolo.py 生成工业示例模型</span>
                <el-button size="small" text type="primary" @click="pickAiModel">上传 ONNX</el-button>
                <input ref="aiModelInput" type="file" accept=".onnx" style="display:none" @change="onAiModelFile" />
              </div>
            </div>
          </div>
        </div>

        <div v-if="stats" class="p-sec p-result">
          <div class="p-sec-hd">
            <span class="p-sec-t">运行结果</span>
            <span class="p-badge" :class="hitState">{{ badgeText }}</span>
            <span v-if="itemCount" class="p-sec-n">{{ itemCount }} 条</span>
          </div>
          <div class="p-sec-body">
            <div v-if="resultRows.length" class="res-grid">
              <div v-for="r in resultRows" :key="r.key" class="res-row">
                <span>{{ r.label }}</span><b>{{ r.value }}</b>
              </div>
            </div>
            <div v-if="stats.error" class="res-err">{{ stats.error }}</div>
            <div v-else-if="!resultRows.length" class="res-empty">暂无可用结果字段</div>
          </div>
        </div>

        <el-button size="small" type="danger" plain class="danger" :icon="Delete" @click="remove">删除节点</el-button>
      </template>
    </template>

    <div v-else class="empty">
      <b>未选择节点</b><br />
      选中画布上的节点后，在这里编辑参数并查看运行结果。<br />
      模板匹配 / 轮廓匹配节点可从左侧「模板」页点击套用模板。
    </div>

    <ContourTrainDialog v-model="showTrain" :node="node" @saved="onTrained" />
  </div>
</template>
