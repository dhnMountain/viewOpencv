<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, Delete, Upload, Picture, VideoPlay, EditPen } from '@element-plus/icons-vue'
import { api } from '../api'
import TrainDialog from './TrainDialog.vue'

const emit = defineEmits(['use-model'])

const CLASS_COLORS = [
  '#f56c6c', '#4a9eff', '#3ddc97', '#f5a524', '#a78bfa',
  '#22d3ee', '#f472b6', '#fb923c', '#34d399', '#facc15'
]
const HANDLES = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']

const TASK_LABEL = { detect: '目标检测', classify: '整图分类', segment: '实例分割', pose: '姿态关键点', obb: '旋转框' }
const datasets = ref([])
const activeDatasetId = ref('')
const detail = ref(null)
const classes = ref([])
const images = computed(() => (detail.value && detail.value.images) || [])
const activeImageId = ref('')
function emptyLabel() { return { name: '', width: 0, height: 0, boxes: [], polygons: [], obbs: [], classId: -1 } }
const label = ref(emptyLabel())
const activeClassIdx = ref(0)
const selectedBox = ref(-1)
const selectedPoly = ref(-1)
const selectedObb = ref(-1)
const polyDraft = ref([])
const polyCursor = ref(null)
let vpDrag = null
// 姿态：先画框，再按顺序点关键点；点满 K 个自动成为实例
const posePending = ref(null)   // { cls, x, y, w, h }
const posePoints = ref([])      // [[x,y], ...]
// OBB 交互：移动/旋转/角点缩放
let obbDrag = null
const createDlg = ref(false)
const newDsName = ref('')
const newDsTask = ref('detect')
const newDsKpts = ref('轴心,杆端,基准点')
const tool = ref('draw')
const filterMode = ref('all')
const newClass = ref('')
const scale = ref(1)
const imgLoaded = ref(false)
const dirty = ref(false)
const saving = ref(false)
const trainDlg = ref(false)
const fileInput = ref(null)
const stageRef = ref(null)
const wrapRef = ref(null)
const draft = ref(null)
const drag = ref(null)
let saveTimer = null

const task = computed(() => (detail.value && detail.value.task) || 'detect')
const taskLabel = computed(() => TASK_LABEL[task.value] || '目标检测')
const kptNames = computed(() => {
  const n = (detail.value && detail.value.kptNames) || []
  return n.length ? n : ['点1', '点2', '点3']
})
const kptCount = computed(() => kptNames.value.length)
const posePendingStyle = computed(() => {
  const p = posePending.value
  if (!p) return {}
  return {
    left: `${p.x * scale.value}px`, top: `${p.y * scale.value}px`,
    width: `${p.w * scale.value}px`, height: `${p.h * scale.value}px`,
    borderColor: classColor(p.cls)
  }
})
const activeDataset = computed(() =>
  datasets.value.find(d => d.id === activeDatasetId.value) || null)
const activeImage = computed(() =>
  images.value.find(i => i.id === activeImageId.value) || null)
const labeledCount = computed(() => images.value.filter(i => (i.boxCount || 0) > 0).length)
const filteredImages = computed(() => {
  if (filterMode.value === 'unlabeled') return images.value.filter(i => !i.boxCount)
  return images.value
})
const imageUrl = computed(() =>
  activeDatasetId.value && activeImageId.value
    ? `/api/datasets/${activeDatasetId.value}/images/${activeImageId.value}`
    : '')
const imageIndex = computed(() =>
  Math.max(0, images.value.findIndex(i => i.id === activeImageId.value)))
const wrapStyle = computed(() => ({
  width: `${Math.max(0, label.value.width) * scale.value}px`,
  height: `${Math.max(0, label.value.height) * scale.value}px`
}))
const draftRect = computed(() => {
  const d = draft.value
  if (!d) return null
  const x = Math.min(d.x0, d.x1)
  const y = Math.min(d.y0, d.y1)
  const w = Math.abs(d.x1 - d.x0)
  const h = Math.abs(d.y1 - d.y0)
  return w >= 1 && h >= 1 ? { x, y, w, h } : null
})
const draftStyle = computed(() => {
  const r = draftRect.value
  if (!r) return {}
  return {
    left: `${r.x * scale.value}px`, top: `${r.y * scale.value}px`,
    width: `${r.w * scale.value}px`, height: `${r.h * scale.value}px`
  }
})
const draftPolyPoints = computed(() => {
  const pts = [...polyDraft.value]
  if (polyCursor.value) pts.push([polyCursor.value.x, polyCursor.value.y])
  return pts.map(([x, y]) => `${x},${y}`).join(' ')
})
function polyPoints(p) { return (p.points || []).map(([x, y]) => `${x},${y}`).join(' ') }
function polyArea(p) {
  const pts = p.points || []
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i]
    const [x2, y2] = pts[(i + 1) % pts.length]
    s += x1 * y2 - x2 * y1
  }
  return Math.abs(s) / 2
}
function imageStatus(img) {
  if (task.value === 'classify') {
    return (img.classId >= 0 && classes.value[img.classId]) ? classes.value[img.classId] : '未标注'
  }
  if (task.value === 'segment') return img.boxCount ? `多边形 ${img.boxCount}` : '未标注'
  if (task.value === 'pose') return img.boxCount ? `姿态 ${img.boxCount}` : '未标注'
  if (task.value === 'obb') return img.boxCount ? `旋转框 ${img.boxCount}` : '未标注'
  return img.boxCount ? `已标 ${img.boxCount}` : '未标注'
}
// OBB 四角点（与后端 / 训练导出同一约定）
function obbCorners(o) {
  const a = (Number(o.angle) || 0) * Math.PI / 180
  const c = Math.cos(a), s = Math.sin(a)
  const dxw = (Number(o.w) || 0) / 2 * c, dyw = (Number(o.w) || 0) / 2 * s
  const dxh = -(Number(o.h) || 0) / 2 * s, dyh = (Number(o.h) || 0) / 2 * c
  return [
    [o.cx + dxw + dxh, o.cy + dyw + dyh],
    [o.cx + dxw - dxh, o.cy + dyw - dyh],
    [o.cx - dxw - dxh, o.cy - dyw - dyh],
    [o.cx - dxw + dxh, o.cy - dyw + dyh]
  ]
}
function obbPoints(o) {
  return obbCorners(o).map(([x, y]) => `${x},${y}`).join(' ')
}
function normDeg(d) {
  const a = ((d + 90) % 180 + 180) % 180
  return a - 90
}
function obbRotateHandle(o) {
  const a = (Number(o.angle) || 0) * Math.PI / 180
  const dist = Math.sqrt(Math.pow(o.w / 2, 2) + Math.pow(o.h / 2, 2)) + 26 / scale.value
  return [o.cx + Math.sin(a) * dist, o.cy - Math.cos(a) * dist]
}
function kptPath(list) {
  return (list || []).map(k => `${k[0]},${k[1]}`).join(' ')
}
const trainCount = computed(() => {
  const n = images.value.length
  if (n < 2) return n
  const val = Math.max(1, Math.round(n * 0.2))
  return n - val
})
const valCount = computed(() => {
  const n = images.value.length
  if (n < 1) return 0
  if (n < 2) return n
  return Math.max(1, Math.round(n * 0.2))
})

function classColor(i) { return CLASS_COLORS[((i % CLASS_COLORS.length) + CLASS_COLORS.length) % CLASS_COLORS.length] }
function classLabel(i) { return classes.value[i] || `类别${i + 1}` }
function boxStyle(b) {
  return {
    left: `${b.x * scale.value}px`, top: `${b.y * scale.value}px`,
    width: `${b.w * scale.value}px`, height: `${b.h * scale.value}px`,
    borderColor: classColor(b.cls)
  }
}
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)) }

/* ---------------- 数据集 ---------------- */
async function loadDatasets(preferId) {
  try {
    datasets.value = await api.get('/api/datasets')
  } catch (e) {
    datasets.value = []
    ElMessage.error('数据集列表加载失败: ' + e.message)
    return
  }
  const want = preferId || activeDatasetId.value
  if (want && datasets.value.some(d => d.id === want)) {
    await openDataset(want)
  } else if (datasets.value.length) {
    await openDataset(datasets.value[0].id)
  } else {
    activeDatasetId.value = ''
    detail.value = null
    classes.value = []
    activeImageId.value = ''
    label.value = emptyLabel()
  }
}

async function openDataset(id) {
  if (dirty.value) await saveLabel()
  try {
    detail.value = await api.get(`/api/datasets/${id}`)
  } catch (e) {
    ElMessage.error('数据集打开失败: ' + e.message)
    return
  }
  activeDatasetId.value = id
  classes.value = detail.value.classes || []
  activeClassIdx.value = Math.min(activeClassIdx.value, Math.max(0, classes.value.length - 1))
  selectedBox.value = -1
  selectedPoly.value = -1
  selectedObb.value = -1
  polyDraft.value = []
  polyCursor.value = null
  posePending.value = null
  posePoints.value = []
  obbDrag = null
  draft.value = null
  tool.value = task.value === 'segment' ? 'poly' : 'draw'
  const first = images.value.find(i => i.id === activeImageId.value) || images.value[0]
  if (first) await selectImage(first.id)
  else {
    activeImageId.value = ''
    label.value = emptyLabel()
    imgLoaded.value = false
    dirty.value = false
  }
}

function onDatasetSelect(id) {
  if (id && id !== activeDatasetId.value) openDataset(id)
}

function openCreate() {
  newDsName.value = `数据集 ${datasets.value.length + 1}`
  newDsTask.value = 'detect'
  createDlg.value = true
}

async function createDataset() {
  const name = (newDsName.value || '').trim()
  const t = newDsTask.value
  try {
    const q = new URLSearchParams({ name, task: t })
    if (t === 'pose') q.set('kpts', (newDsKpts.value || '').trim())
    const res = await api.post('/api/datasets?' + q.toString())
    createDlg.value = false
    ElMessage.success(`已创建「${name || '数据集'}」（${TASK_LABEL[t] || t}）`)
    await loadDatasets(res.id)
  } catch (e) {
    ElMessage.error('创建失败: ' + e.message)
  }
}

async function removeDataset() {
  if (!activeDatasetId.value) return
  const name = (detail.value && detail.value.name) || activeDatasetId.value
  try {
    await ElMessageBox.confirm(`删除数据集「${name}」？图片与标注将一并删除，不可撤销。`, '删除数据集', {
      type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消'
    })
  } catch (e) { return }
  try {
    await api.del(`/api/datasets/${activeDatasetId.value}`)
    dirty.value = false
    activeDatasetId.value = ''
    detail.value = null
    ElMessage.success('数据集已删除')
    await loadDatasets()
  } catch (e) {
    ElMessage.error('删除失败: ' + e.message)
  }
}

async function fetchDetail() {
  if (!activeDatasetId.value) return
  try {
    detail.value = await api.get(`/api/datasets/${activeDatasetId.value}`)
    classes.value = detail.value.classes || []
  } catch (e) {
    ElMessage.error('刷新数据集失败: ' + e.message)
  }
}

/* ---------------- 图片 ---------------- */
function pickImages() {
  if (!activeDatasetId.value) {
    ElMessage.warning('请先新建或选择数据集')
    return
  }
  fileInput.value && fileInput.value.click()
}

async function onFiles(e) {
  const files = Array.from((e.target && e.target.files) || [])
  if (e.target) e.target.value = ''
  if (!files.length) return
  if (!activeDatasetId.value) return
  let ok = 0
  let lastId = ''
  for (const f of files) {
    try {
      const res = await api.upload(
        `/api/datasets/${activeDatasetId.value}/images?name=${encodeURIComponent(f.name)}`, f)
      ok++
      if (res.image && res.image.id) lastId = res.image.id
    } catch (err) {
      ElMessage.error(`${f.name}: ${err.message}`)
    }
  }
  if (!ok) return
  await fetchDetail()
  if (lastId) await selectImage(lastId)
  ElMessage.success(`已导入 ${ok} 张图片`)
}

async function captureSource() {
  if (!activeDatasetId.value) {
    ElMessage.warning('请先新建或选择数据集')
    return
  }
  try {
    const r = await fetch('/api/source/image')
    if (!r.ok) {
      let msg = `HTTP ${r.status}`
      try { const j = await r.json(); if (j && j.error) msg = j.error } catch (e) { /* ignore */ }
      throw new Error(msg)
    }
    const blob = await r.blob()
    const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14)
    const res = await api.upload(
      `/api/datasets/${activeDatasetId.value}/images?name=${encodeURIComponent('source_' + stamp + '.jpg')}`,
      blob)
    await fetchDetail()
    if (res.image && res.image.id) await selectImage(res.image.id)
    ElMessage.success('已从数据源抓取一张图片')
  } catch (e) {
    ElMessage.error('抓图失败: ' + e.message)
  }
}

async function selectImage(uid, opts = {}) {
  if (!uid || !activeDatasetId.value) return
  if (dirty.value && !opts.skipSave) await saveLabel()
  selectedBox.value = -1
  selectedPoly.value = -1
  selectedObb.value = -1
  polyDraft.value = []
  polyCursor.value = null
  posePending.value = null
  posePoints.value = []
  obbDrag = null
  draft.value = null
  drag.value = null
  activeImageId.value = uid
  imgLoaded.value = false
  try {
    const lb = await api.get(`/api/datasets/${activeDatasetId.value}/labels/${uid}`)
    label.value = {
      name: lb.name || '',
      width: lb.width || 0,
      height: lb.height || 0,
      boxes: (lb.boxes || []).map(b => {
        const row = { cls: Number(b.cls) || 0, x: Number(b.x) || 0, y: Number(b.y) || 0, w: Number(b.w) || 0, h: Number(b.h) || 0 }
        if (Array.isArray(b.kpts)) {
          row.kpts = b.kpts.map(k => [Number(k[0]) || 0, Number(k[1]) || 0, k.length >= 3 ? Number(k[2]) : 2])
        }
        return row
      }),
      polygons: (lb.polygons || []).map(p => ({ cls: Number(p.cls) || 0, points: (p.points || []).map(pt => [Number(pt[0]) || 0, Number(pt[1]) || 0]) })),
      obbs: (lb.obbs || []).map(o => ({ cls: Number(o.cls) || 0, cx: Number(o.cx) || 0, cy: Number(o.cy) || 0, w: Number(o.w) || 0, h: Number(o.h) || 0, angle: Number(o.angle) || 0 })),
      classId: Number.isInteger(lb.classId) ? lb.classId : -1
    }
  } catch (e) {
    label.value = emptyLabel()
    ElMessage.error('标注加载失败: ' + e.message)
  }
  dirty.value = false
}

async function stepImage(delta) {
  if (!images.value.length) return
  const i = images.value.findIndex(x => x.id === activeImageId.value)
  const next = clamp((i < 0 ? 0 : i) + delta, 0, images.value.length - 1)
  if (next === i) return
  await selectImage(images.value[next].id)
}

async function deleteActiveImage() {
  if (!activeImageId.value) return
  const idx = images.value.findIndex(x => x.id === activeImageId.value)
  try {
    await ElMessageBox.confirm('删除当前图片？标注也会一并删除。', '删除图片', {
      type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消'
    })
  } catch (e) { return }
  try {
    clearTimeout(saveTimer)
    dirty.value = false
    await api.del(`/api/datasets/${activeDatasetId.value}/images/${activeImageId.value}`)
    await fetchDetail()
    if (!images.value.length) {
      activeImageId.value = ''
      label.value = emptyLabel()
      imgLoaded.value = false
    } else {
      const next = images.value[Math.min(Math.max(0, idx), images.value.length - 1)]
      await selectImage(next.id, { skipSave: true })
    }
    ElMessage.success('图片已删除')
  } catch (e) {
    ElMessage.error('删除图片失败: ' + e.message)
  }
}

/* ---------------- 标注保存 ---------------- */
let savePromise = null
function markDirty() {
  dirty.value = true
  clearTimeout(saveTimer)
  saveTimer = setTimeout(() => { saveLabel() }, 600)
}

async function saveLabel() {
  if (!dirty.value || !activeDatasetId.value || !activeImageId.value) return
  if (savePromise) await savePromise
  const dsId = activeDatasetId.value
  const uid = activeImageId.value
  const t = task.value
  let payload
  let count = 0
  if (t === 'classify') {
    payload = { classId: label.value.classId }
    count = label.value.classId >= 0 ? 1 : 0
  } else if (t === 'pose') {
    payload = {
      boxes: label.value.boxes.map(b => ({
        cls: b.cls, x: Math.round(b.x * 10) / 10, y: Math.round(b.y * 10) / 10,
        w: Math.round(b.w * 10) / 10, h: Math.round(b.h * 10) / 10,
        kpts: (b.kpts || []).map(k => [Math.round(k[0] * 10) / 10, Math.round(k[1] * 10) / 10, k[2] ?? 2])
      }))
    }
    count = payload.boxes.length
  } else if (t === 'obb') {
    payload = {
      obbs: label.value.obbs.map(o => ({
        cls: o.cls, cx: Math.round(o.cx * 10) / 10, cy: Math.round(o.cy * 10) / 10,
        w: Math.round(o.w * 10) / 10, h: Math.round(o.h * 10) / 10,
        angle: Math.round(normDeg(Number(o.angle) || 0) * 10) / 10
      }))
    }
    count = payload.obbs.length
  } else if (t === 'segment') {
    payload = {
      polygons: label.value.polygons.map(p => ({
        cls: p.cls,
        points: p.points.map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10])
      }))
    }
    count = payload.polygons.length
  } else {
    payload = {
      boxes: label.value.boxes.map(b => ({
        cls: b.cls, x: Math.round(b.x * 10) / 10, y: Math.round(b.y * 10) / 10,
        w: Math.round(b.w * 10) / 10, h: Math.round(b.h * 10) / 10
      }))
    }
    count = payload.boxes.length
  }
  saving.value = true
  savePromise = (async () => {
    try {
      await api.put(`/api/datasets/${dsId}/labels/${uid}`, payload)
      if (activeDatasetId.value === dsId && activeImageId.value === uid) dirty.value = false
      const im = images.value.find(i => i.id === uid)
      if (im) {
        im.boxCount = count
        im.labeled = count > 0
        if (t === 'classify') im.classId = label.value.classId
      }
    } catch (e) {
      ElMessage.error('标注保存失败: ' + e.message)
    } finally {
      saving.value = false
      savePromise = null
    }
  })()
  await savePromise
}

/* ---------------- 类别 ---------------- */
async function addClass() {
  if (!activeDatasetId.value) return
  const name = newClass.value.trim()
  if (!name) return
  if (classes.value.includes(name)) {
    ElMessage.warning('类别已存在')
    return
  }
  const next = [...classes.value, name]
  try {
    await api.put(`/api/datasets/${activeDatasetId.value}/classes`, { classes: next })
    classes.value = next
    if (detail.value) detail.value.classes = next
    newClass.value = ''
    activeClassIdx.value = next.length - 1
    ElMessage.success(`已添加类别「${name}」`)
  } catch (e) {
    ElMessage.error('添加类别失败: ' + e.message)
  }
}

async function renameClass(i) {
  const old = classes.value[i]
  let value = old
  try {
    const r = await ElMessageBox.prompt('类别名称', '重命名类别', {
      inputValue: old, confirmButtonText: '保存', cancelButtonText: '取消'
    })
    value = (r.value || '').trim()
  } catch (e) { return }
  if (!value || value === old) return
  if (classes.value.includes(value)) {
    ElMessage.warning('类别已存在')
    return
  }
  const next = [...classes.value]
  next[i] = value
  try {
    await api.put(`/api/datasets/${activeDatasetId.value}/classes`, { classes: next })
    classes.value = next
    if (detail.value) detail.value.classes = next
    ElMessage.success('已重命名')
  } catch (e) {
    ElMessage.error('重命名失败: ' + e.message)
  }
}

async function removeClass(i) {
  const name = classes.value[i]
  const tip = task.value === 'classify'
    ? `删除类别「${name}」？该类图片会变为未标注，后续类别索引前移。`
    : `删除类别「${name}」？该类的标注会被删除，后续类别索引前移。`
  try {
    await ElMessageBox.confirm(tip, '删除类别', {
      type: 'warning', confirmButtonText: '删除', cancelButtonText: '取消'
    })
  } catch (e) { return }
  try {
    const res = await api.del(`/api/datasets/${activeDatasetId.value}/classes/${i}`)
    classes.value = res.classes || []
    activeClassIdx.value = Math.min(activeClassIdx.value, Math.max(0, classes.value.length - 1))
    await fetchDetail()
    if (activeImageId.value) await selectImage(activeImageId.value, { skipSave: true })
    ElMessage.success('类别已删除')
  } catch (e) {
    ElMessage.error('删除类别失败: ' + e.message)
  }
}

/* ---------------- 画布交互 ---------------- */
function onImgLoad() {
  imgLoaded.value = true
  nextTick(() => fitZoom())
}
function onImgError() {
  ElMessage.error('图片加载失败')
}

function fitZoom() {
  const st = stageRef.value
  const w = label.value.width
  const h = label.value.height
  if (!st || !w || !h) return
  const s = Math.min(1.5, Math.max(0.05, Math.min((st.clientWidth - 36) / w, (st.clientHeight - 36) / h)))
  scale.value = Math.round(s * 100) / 100
  nextTick(() => {
    if (!st) return
    st.scrollLeft = Math.max(0, (w * scale.value - st.clientWidth) / 2)
    st.scrollTop = Math.max(0, (h * scale.value - st.clientHeight) / 2)
  })
}
function zoomBy(f) {
  scale.value = clamp(Math.round(scale.value * f * 100) / 100, 0.05, 6)
}
function onWheel(e) {
  if (!imgLoaded.value) return
  const st = stageRef.value
  const old = scale.value
  zoomBy(e.deltaY < 0 ? 1.12 : 0.89)
  if (!st || scale.value === old) return
  nextTick(() => {
    st.scrollLeft = (st.scrollLeft + st.clientWidth / 2) * (scale.value / old) - st.clientWidth / 2
    st.scrollTop = (st.scrollTop + st.clientHeight / 2) * (scale.value / old) - st.clientHeight / 2
  })
}

function imgPoint(e) {
  const r = wrapRef.value.getBoundingClientRect()
  return { x: (e.clientX - r.left) / scale.value, y: (e.clientY - r.top) / scale.value }
}
function clampPoint(p) {
  return {
    x: clamp(p.x, 0, label.value.width),
    y: clamp(p.y, 0, label.value.height)
  }
}

function onStageDown(e) {
  if (e.button !== 0) return
  if (!imgLoaded.value) return
  if (task.value === 'segment') {
    if (tool.value === 'select') { selectedPoly.value = -1; return }
    if (tool.value === 'poly') {
      if (!classes.value.length) {
        ElMessage.warning('请在右侧先添加类别')
        return
      }
      const p = clampPoint(imgPoint(e))
      const last = polyDraft.value[polyDraft.value.length - 1]
      // 双击会触发两次 pointerdown：与上一点过近则忽略，避免重复顶点
      if (last && Math.hypot(last[0] - p.x, last[1] - p.y) < 4) return
      polyDraft.value.push([p.x, p.y])
      selectedPoly.value = -1
    }
    return
  }
  if (task.value === 'pose') {
    if (posePending.value) {
      const p = clampPoint(imgPoint(e))
      posePoints.value.push([p.x, p.y])
      if (posePoints.value.length >= kptCount.value) {
        const pd = posePending.value
        const kpts = posePoints.value.slice(0, kptCount.value).map(([x, y]) => [x, y, 2])
        label.value.boxes.push({ cls: pd.cls, x: pd.x, y: pd.y, w: pd.w, h: pd.h, kpts })
        selectedBox.value = label.value.boxes.length - 1
        posePending.value = null
        posePoints.value = []
        markDirty()
      }
      return
    }
    if (tool.value === 'select') { selectedBox.value = -1; return }
    if (!classes.value.length) {
      ElMessage.warning('请在右侧先添加类别')
      return
    }
    const p0 = clampPoint(imgPoint(e))
    selectedBox.value = -1
    draft.value = { x0: p0.x, y0: p0.y, x1: p0.x, y1: p0.y }
    window.addEventListener('pointermove', onDrawMove)
    window.addEventListener('pointerup', onDrawUp, { once: true })
    return
  }
  if (task.value === 'obb') {
    if (tool.value === 'select') { selectedObb.value = -1; return }
    if (!classes.value.length) {
      ElMessage.warning('请在右侧先添加类别')
      return
    }
    const p0 = clampPoint(imgPoint(e))
    selectedObb.value = -1
    draft.value = { x0: p0.x, y0: p0.y, x1: p0.x, y1: p0.y }
    window.addEventListener('pointermove', onDrawMove)
    window.addEventListener('pointerup', onDrawUp, { once: true })
    return
  }
  if (task.value !== 'detect') return
  if (tool.value === 'select') {
    selectedBox.value = -1
    return
  }
  if (!classes.value.length) {
    ElMessage.warning('请在右侧先添加类别')
    return
  }
  const p = clampPoint(imgPoint(e))
  selectedBox.value = -1
  draft.value = { x0: p.x, y0: p.y, x1: p.x, y1: p.y }
  window.addEventListener('pointermove', onDrawMove)
  window.addEventListener('pointerup', onDrawUp, { once: true })
}
function selectPoseBox(i) {
  selectedBox.value = i
  selectedPoly.value = -1
  selectedObb.value = -1
}
function cancelPosePending() {
  posePending.value = null
  posePoints.value = []
}
/* ---------------- OBB 交互：移动 / 旋转 / 角点缩放 ---------------- */
function startObbMove(e, i) {
  if (e.button !== 0 || !label.value.obbs[i]) return
  selectedObb.value = i
  const p = imgPoint(e)
  const o = label.value.obbs[i]
  obbDrag = { mode: 'move', idx: i, sx: p.x, sy: p.y, orig: { cx: o.cx, cy: o.cy } }
  window.addEventListener('pointermove', onObbMove)
  window.addEventListener('pointerup', onObbUp, { once: true })
}
function startObbRotate(e, i) {
  if (e.button !== 0 || !label.value.obbs[i]) return
  e.stopPropagation()
  e.preventDefault()
  selectedObb.value = i
  obbDrag = { mode: 'rotate', idx: i }
  window.addEventListener('pointermove', onObbMove)
  window.addEventListener('pointerup', onObbUp, { once: true })
}
function startObbScale(e, i, corner) {
  if (e.button !== 0 || !label.value.obbs[i]) return
  e.stopPropagation()
  e.preventDefault()
  selectedObb.value = i
  obbDrag = { mode: 'scale', idx: i, corner }
  window.addEventListener('pointermove', onObbMove)
  window.addEventListener('pointerup', onObbUp, { once: true })
}
function onObbMove(e) {
  if (!obbDrag) return
  const o = label.value.obbs[obbDrag.idx]
  if (!o) return
  const p = imgPoint(e)
  if (obbDrag.mode === 'move') {
    o.cx = clamp(obbDrag.orig.cx + (p.x - obbDrag.sx), 0, label.value.width)
    o.cy = clamp(obbDrag.orig.cy + (p.y - obbDrag.sy), 0, label.value.height)
  } else if (obbDrag.mode === 'rotate') {
    const deg = Math.atan2(p.y - o.cy, p.x - o.cx) * 180 / Math.PI + 90
    o.angle = normDeg(deg)
  } else if (obbDrag.mode === 'scale') {
    const a = (Number(o.angle) || 0) * Math.PI / 180
    const dx = p.x - o.cx, dy = p.y - o.cy
    const lx = dx * Math.cos(a) + dy * Math.sin(a)
    const ly = -dx * Math.sin(a) + dy * Math.cos(a)
    o.w = Math.max(4, Math.abs(lx) * 2)
    o.h = Math.max(4, Math.abs(ly) * 2)
  }
}
function onObbUp() {
  window.removeEventListener('pointermove', onObbMove)
  obbDrag = null
  markDirty()
}
function onStageMove(e) {
  if (task.value !== 'segment' || tool.value !== 'poly' || !polyDraft.value.length) return
  polyCursor.value = clampPoint(imgPoint(e))
}
function onStageDblClick(e) {
  if (task.value === 'segment' && tool.value === 'poly') {
    e.preventDefault()
    finishPoly()
  }
}
function finishPoly() {
  if (task.value !== 'segment') return
  const pts = polyDraft.value
  if (pts.length < 3) {
    ElMessage.warning('多边形至少需要 3 个点')
    return
  }
  const cls = clamp(activeClassIdx.value, 0, Math.max(0, classes.value.length - 1))
  label.value.polygons.push({ cls, points: pts.map(([x, y]) => [x, y]) })
  selectedPoly.value = label.value.polygons.length - 1
  polyDraft.value = []
  polyCursor.value = null
  markDirty()
}
function cancelPoly() {
  polyDraft.value = []
  polyCursor.value = null
}
function selectPoly(i) {
  selectedPoly.value = i
  selectedBox.value = -1
}
function startVertexDrag(e, pi, vi) {
  if (e.button !== 0) return
  e.stopPropagation()
  e.preventDefault()
  selectedPoly.value = pi
  vpDrag = { pi, vi }
  window.addEventListener('pointermove', onVertexMove)
  window.addEventListener('pointerup', onVertexUp, { once: true })
}
function onVertexMove(e) {
  if (!vpDrag) return
  const poly = label.value.polygons[vpDrag.pi]
  if (!poly) return
  const p = clampPoint(imgPoint(e))
  poly.points[vpDrag.vi] = [p.x, p.y]
}
function onVertexUp() {
  window.removeEventListener('pointermove', onVertexMove)
  vpDrag = null
  markDirty()
}
function setClassify(i) {
  if (task.value !== 'classify' || !activeImageId.value) return
  if (i < 0 || i >= classes.value.length) return
  label.value.classId = i
  activeClassIdx.value = i
  dirty.value = true
  clearTimeout(saveTimer)
  saveLabel()
}
function clearClassify() {
  if (task.value !== 'classify' || !activeImageId.value) return
  label.value.classId = -1
  dirty.value = true
  clearTimeout(saveTimer)
  saveLabel()
}
function onClassPick(i) {
  if (task.value === 'classify') { setClassify(i); return }
  activeClassIdx.value = i
  if (task.value === 'segment' && selectedPoly.value >= 0) {
    const p = label.value.polygons[selectedPoly.value]
    if (p && p.cls !== i) { p.cls = i; markDirty() }
  } else if (task.value === 'detect' && selectedBox.value >= 0) {
    const b = label.value.boxes[selectedBox.value]
    if (b && b.cls !== i) { b.cls = i; markDirty() }
  }
}
function onDrawMove(e) {
  if (!draft.value) return
  const p = clampPoint(imgPoint(e))
  draft.value.x1 = p.x
  draft.value.y1 = p.y
}
function onDrawUp() {
  window.removeEventListener('pointermove', onDrawMove)
  const d = draft.value
  draft.value = null
  if (!d) return
  const x = Math.min(d.x0, d.x1)
  const y = Math.min(d.y0, d.y1)
  const w = Math.abs(d.x1 - d.x0)
  const h = Math.abs(d.y1 - d.y0)
  if (w < 3 || h < 3) return
  const cls = clamp(activeClassIdx.value, 0, Math.max(0, classes.value.length - 1))
  if (task.value === 'obb') {
    if (w < 4 || h < 4) return
    label.value.obbs.push({ cls, cx: x + w / 2, cy: y + h / 2, w, h, angle: 0 })
    selectedObb.value = label.value.obbs.length - 1
    markDirty()
    return
  }
  if (task.value === 'pose') {
    if (w < 6 || h < 6) return
    posePending.value = { cls, x, y, w, h }
    posePoints.value = []
    selectedBox.value = -1
    return
  }
  label.value.boxes.push({ cls, x, y, w, h })
  selectedBox.value = label.value.boxes.length - 1
  markDirty()
}

function startDrag(e, i, handle) {
  if (e.button !== 0) return
  if (!label.value.boxes[i]) return
  selectedBox.value = i
  const p = imgPoint(e)
  const o = label.value.boxes[i]
  drag.value = {
    idx: i, handle: handle || '', sx: p.x, sy: p.y,
    orig: { x: o.x, y: o.y, w: o.w, h: o.h }
  }
  window.addEventListener('pointermove', onDragMove)
  window.addEventListener('pointerup', onDragUp, { once: true })
}
function onDragMove(e) {
  const d = drag.value
  if (!d) return
  const b = label.value.boxes[d.idx]
  if (!b) return
  const p = imgPoint(e)
  const dx = p.x - d.sx
  const dy = p.y - d.sy
  const W = label.value.width
  const H = label.value.height
  const o = d.orig
  const min = 2
  if (!d.handle) {
    b.x = clamp(o.x + dx, 0, Math.max(0, W - o.w))
    b.y = clamp(o.y + dy, 0, Math.max(0, H - o.h))
    b.w = o.w
    b.h = o.h
  } else {
    let l = o.x
    let t = o.y
    let r = o.x + o.w
    let btm = o.y + o.h
    if (d.handle.includes('w')) l = clamp(o.x + dx, 0, r - min)
    if (d.handle.includes('e')) r = clamp(o.x + o.w + dx, l + min, W)
    if (d.handle.includes('n')) t = clamp(o.y + dy, 0, btm - min)
    if (d.handle.includes('s')) btm = clamp(o.y + o.h + dy, t + min, H)
    b.x = l
    b.y = t
    b.w = r - l
    b.h = btm - t
  }
}
function onDragUp() {
  window.removeEventListener('pointermove', onDragMove)
  drag.value = null
  markDirty()
}

function deleteSelected() {
  if (task.value === 'obb') {
    if (selectedObb.value < 0) return
    label.value.obbs.splice(selectedObb.value, 1)
    selectedObb.value = -1
    markDirty()
    return
  }
  if (task.value === 'segment') {
    if (selectedPoly.value < 0) return
    label.value.polygons.splice(selectedPoly.value, 1)
    selectedPoly.value = -1
    markDirty()
    return
  }
  if (selectedBox.value < 0) return
  label.value.boxes.splice(selectedBox.value, 1)
  selectedBox.value = -1
  markDirty()
}

function onKey(e) {
  const t = e.target
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return
  if (!activeImageId.value) return
  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (task.value === 'segment') {
      if (selectedPoly.value >= 0) { e.preventDefault(); deleteSelected() }
      return
    }
    if (task.value === 'obb') {
      if (selectedObb.value >= 0) { e.preventDefault(); deleteSelected() }
      return
    }
    if (task.value === 'classify') return
    if (selectedBox.value >= 0) {
      e.preventDefault()
      deleteSelected()
    }
    return
  }
  if (e.key === 'Escape') {
    if (task.value === 'segment' && polyDraft.value.length) { cancelPoly(); return }
    if (task.value === 'pose' && posePending.value) { cancelPosePending(); return }
    draft.value = null
    selectedBox.value = -1
    selectedPoly.value = -1
    selectedObb.value = -1
    return
  }
  if (e.key === 'Enter' && task.value === 'segment' && polyDraft.value.length) {
    e.preventDefault()
    finishPoly()
    return
  }
  if ((e.key === '0' || e.key === 'Backspace') && task.value === 'classify') {
    if (e.key === '0') { clearClassify(); return }
  }
  if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') {
    e.preventDefault()
    stepImage(-1)
    return
  }
  if (e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') {
    e.preventDefault()
    stepImage(1)
    return
  }
  if (/^[1-9]$/.test(e.key)) {
    const idx = Number(e.key) - 1
    if (idx < classes.value.length) {
      if (task.value === 'classify') { setClassify(idx); return }
      activeClassIdx.value = idx
      if (task.value === 'obb') {
        if (selectedObb.value >= 0) {
          const o = label.value.obbs[selectedObb.value]
          if (o && o.cls !== idx) { o.cls = idx; markDirty() }
        }
      } else if (task.value === 'segment') {
        if (selectedPoly.value >= 0) {
          const p = label.value.polygons[selectedPoly.value]
          if (p && p.cls !== idx) { p.cls = idx; markDirty() }
        }
      } else if (selectedBox.value >= 0) {
        const b = label.value.boxes[selectedBox.value]
        if (b && b.cls !== idx) {
          b.cls = idx
          markDirty()
        }
      }
    }
  }
}

/* ---------------- 训练 ---------------- */
function openTrain() {
  if (!activeDatasetId.value) return
  if (!classes.value.length) {
    ElMessage.warning('请先添加类别')
    return
  }
  if (images.value.length < 2) {
    ElMessage.warning('至少需要 2 张图片才能训练')
    return
  }
  if (task.value === 'classify') {
    if (classes.value.length < 2) {
      ElMessage.warning('整图分类至少需要 2 个类别')
      return
    }
    const labeled = images.value.filter(i => i.boxCount > 0).length
    if (labeled < 2) {
      ElMessage.warning('至少需要 2 张已标类别的图片才能训练')
      return
    }
  } else if (task.value === 'segment') {
    const labeled = images.value.filter(i => i.boxCount > 0).length
    if (!labeled) {
      ElMessage.warning('至少需要 1 张带多边形的标注图才能训练')
      return
    }
  } else if (task.value === 'pose') {
    const labeled = images.value.filter(i => i.boxCount > 0).length
    if (!labeled) {
      ElMessage.warning('至少需要 1 张带关键点的姿态标注图才能训练')
      return
    }
  } else if (task.value === 'obb') {
    const labeled = images.value.filter(i => i.boxCount > 0).length
    if (!labeled) {
      ElMessage.warning('至少需要 1 张旋转框标注图才能训练')
      return
    }
  }
  if (dirty.value) saveLabel()
  trainDlg.value = true
}
function onTrained(ev) {
  loadDatasets(activeDatasetId.value)
  // 训练完成：通知方案页刷新示例模型状态
  window.dispatchEvent(new Event('vn:models-changed'))
}

/* ---------------- 示例数据（软件自动生成） ---------------- */
const demoDlg = ref(false)
const demoCatalog = ref(null)
const demoGenLoading = ref(false)
const demoProgress = ref(null)
let demoPoll = null
async function refreshDemoCatalog() {
  try { demoCatalog.value = await api.get('/api/demo/catalog') } catch (e) { demoCatalog.value = null }
}
async function openDemoData() {
  demoDlg.value = true
  await refreshDemoCatalog()
}
async function generateDemoData(force) {
  if (demoGenLoading.value) return
  demoGenLoading.value = true
  try {
    await api.post('/api/demo/datasets', { tasks: [], force: !!force })
  } catch (e) { /* 已在生成中时继续轮询进度 */ }
  clearInterval(demoPoll)
  demoPoll = setInterval(async () => {
    try {
      const p = await api.get('/api/demo/datasets/progress')
      demoProgress.value = p
      if (p && !p.running) {
        clearInterval(demoPoll)
        demoPoll = null
        demoGenLoading.value = false
        await refreshDemoCatalog()
        await loadDatasets(activeDatasetId.value)
        if (p && p.error) ElMessage.error('示例数据生成失败: ' + p.error)
        else ElMessage.success('示例数据已就绪（5 个数据集）')
      }
    } catch (e) { /* 忽略轮询失败 */ }
  }, 400)
}
function selectByName(name) {
  const hit = (datasets.value || []).find(d => d.name === name)
  if (hit) {
    onDatasetSelect(hit.id)
    return true
  }
  loadDatasets().then(() => {
    const h2 = (datasets.value || []).find(d => d.name === name)
    if (h2) onDatasetSelect(h2.id)
  })
  return false
}
defineExpose({ selectByName })
function onUseModel(modelPayload) {
  const img = activeImage.value || images.value.find(i => i.boxCount) || images.value[0]
  emit('use-model', {
    task: modelPayload.task || task.value,
    ...modelPayload,
    datasetId: activeDatasetId.value,
    datasetName: detail.value ? detail.value.name : '',
    imageId: img ? img.id : '',
    imageName: img ? img.name : ''
  })
}

onMounted(() => {
  loadDatasets()
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey)
  clearTimeout(saveTimer)
  clearInterval(demoPoll)
  window.removeEventListener('pointermove', onDrawMove)
  window.removeEventListener('pointermove', onDragMove)
  window.removeEventListener('pointermove', onVertexMove)
  window.removeEventListener('pointermove', onObbMove)
  if (dirty.value) saveLabel()
})

watch(activeDatasetId, () => {
  if (selectedBox.value !== -1) selectedBox.value = -1
})
</script>

<template>
  <div class="ds-workspace">
    <div class="ds-bar">
      <span class="ds-label">数据集</span>
      <el-select
        :model-value="activeDatasetId"
        size="small"
        style="width: 236px"
        placeholder="选择数据集"
        @change="onDatasetSelect"
      >
        <el-option
          v-for="d in datasets"
          :key="d.id"
          :label="`${d.name} · ${TASK_LABEL[d.task || 'detect']}`"
          :value="d.id"
        />
      </el-select>
      <el-button size="small" :icon="Plus" @click="openCreate">新建</el-button>
      <el-tooltip content="删除当前数据集（含图片与标注）" placement="bottom" :show-after="400">
        <el-button size="small" :icon="Delete" :disabled="!activeDatasetId" @click="removeDataset">删除</el-button>
      </el-tooltip>
      <el-button size="small" :icon="Upload" :disabled="!activeDatasetId" @click="pickImages">导入图片</el-button>
      <el-tooltip content="把当前方案数据源的图像加入数据集，作为 NG / 困难样本" placement="bottom" :show-after="400">
        <el-button size="small" :disabled="!activeDatasetId" @click="captureSource">从数据源抓图</el-button>
      </el-tooltip>
      <el-tooltip content="生成 / 补齐五类 YOLO 示例数据集（软件自动绘制，无需脚本）" placement="bottom" :show-after="400">
        <el-button size="small" @click="openDemoData">示例数据</el-button>
      </el-tooltip>
      <span v-if="detail" class="ds-task-badge" :class="'t-' + task">{{ taskLabel }}</span>
      <span v-if="detail" class="ds-stats">
        图片 {{ images.length }} · 已标 {{ labeledCount }} · 类别 {{ classes.length }}
      </span>
      <span class="ds-spacer"></span>
      <el-button
        size="small"
        type="primary"
        :icon="VideoPlay"
        :disabled="!activeDatasetId || images.length < 2"
        @click="openTrain"
      >训练模型</el-button>
      <input ref="fileInput" type="file" accept="image/*" multiple style="display:none" @change="onFiles" />
    </div>

    <div v-if="!activeDatasetId" class="ds-empty ds-empty-main">
      <el-icon><Picture /></el-icon>
      <p>还没有数据集</p>
      <p class="sub">新建数据集 → 导入图片 → 在画布上标注 → 训练模型，全程在应用内完成。</p>
      <el-button type="primary" size="small" @click="createDataset">新建数据集</el-button>
    </div>

    <div v-else class="ds-main">
      <aside class="ds-side ds-images">
        <div class="ds-side-hd">
          <span>图片列表</span>
          <span class="mut">{{ labeledCount }} / {{ images.length }}</span>
        </div>
        <div class="ds-filter">
          <span class="chip" :class="{ on: filterMode === 'all' }" @click="filterMode = 'all'">全部</span>
          <span class="chip" :class="{ on: filterMode === 'unlabeled' }" @click="filterMode = 'unlabeled'">未标 {{ images.length - labeledCount }}</span>
        </div>
        <div class="ds-img-list">
          <div
            v-for="img in filteredImages"
            :key="img.id"
            class="ds-img-item"
            :class="{ on: img.id === activeImageId }"
            @click="selectImage(img.id)"
          >
            <img :src="`/api/datasets/${activeDatasetId}/images/${img.id}`" alt="" />
            <div class="ds-img-meta">
              <div class="nm">{{ img.name }}</div>
              <div class="sub">{{ imageStatus(img) }}</div>
            </div>
          </div>
          <div v-if="!filteredImages.length" class="ds-empty-small">
            {{ images.length ? '没有符合条件的图片' : '还没有图片，点击「导入图片」或「从数据源抓图」' }}
          </div>
        </div>
        <div class="ds-side-ft">切图 / 失焦自动保存</div>
      </aside>

      <section class="ds-center" :class="{ 'is-classify': task === 'classify' }">
        <!-- 整图分类：点击类别即标注 -->
        <template v-if="task === 'classify'">
          <div class="ds-toolbar">
            <span class="ds-tip">整图分类：给当前图片选择一个类别（点击即保存）</span>
            <span class="ds-spacer"></span>
            <el-button size="small" :disabled="!activeImageId" @click="deleteActiveImage">删除图片</el-button>
          </div>
          <div class="ds-stage ds-cls-stage">
            <div v-if="!activeImageId" class="ds-empty">
              <p>选择左侧图片开始打标</p>
            </div>
            <template v-else>
              <img :src="imageUrl" class="ds-cls-img" draggable="false" />
              <div class="ds-cls-bar">
                <button
                  v-for="(c, i) in classes"
                  :key="i"
                  class="ds-cls-btn"
                  :class="{ on: label.classId === i }"
                  :style="label.classId === i ? { borderColor: classColor(i), color: classColor(i) } : {}"
                  @click="setClassify(i)"
                >
                  <span class="dot" :style="{ background: classColor(i) }"></span>{{ c }}
                </button>
                <button class="ds-cls-btn clear" :class="{ on: label.classId === -1 }" @click="clearClassify">未标注</button>
              </div>
            </template>
            <div v-if="activeImageId" class="ds-page">{{ imageIndex + 1 }} / {{ images.length }}</div>
            <div v-if="saving" class="ds-saving">保存中…</div>
          </div>
          <div class="ds-hints">
            <span>A / D 切换图片</span>
            <span>点击类别按钮 / 按 1–9 选择类别</span>
            <span>按 0 清除标注</span>
          </div>
        </template>

        <!-- 检测框 / 实例分割 -->
        <template v-else>
          <div class="ds-toolbar">
            <el-button size="small" :type="tool === 'select' ? 'primary' : ''" @click="tool = 'select'">选择</el-button>
            <el-button v-if="task === 'detect'" size="small" :type="tool === 'draw' ? 'primary' : ''" @click="tool = 'draw'">画框</el-button>
            <el-button v-else-if="task === 'segment'" size="small" :type="tool === 'poly' ? 'primary' : ''" @click="tool = 'poly'">多边形</el-button>
            <el-button v-else-if="task === 'pose'" size="small" :type="tool === 'draw' ? 'primary' : ''" @click="tool = 'draw'">画框+关键点</el-button>
            <el-button v-else size="small" :type="tool === 'draw' ? 'primary' : ''" @click="tool = 'draw'">旋转框</el-button>
            <template v-if="task === 'segment' && polyDraft.length">
              <el-button size="small" type="success" plain @click="finishPoly">闭合（{{ polyDraft.length }} 点）</el-button>
              <el-button size="small" @click="cancelPoly">取消</el-button>
            </template>
            <span v-if="task === 'pose' && posePending" class="ds-tip pose-tip">
              关键点 {{ posePoints.length + 1 }}/{{ kptCount }}：{{ kptNames[posePoints.length] || '' }}
              <el-button size="small" text @click="cancelPosePending">取消</el-button>
            </span>
            <span class="ds-tb-sep"></span>
            <el-button size="small" @click="zoomBy(0.85)">缩小</el-button>
            <span class="ds-zoom">{{ Math.round(scale * 100) }}%</span>
            <el-button size="small" @click="zoomBy(1.18)">放大</el-button>
            <el-button size="small" @click="fitZoom">适应</el-button>
            <span class="ds-spacer"></span>
            <el-button size="small" :disabled="task === 'segment' ? selectedPoly < 0 : task === 'obb' ? selectedObb < 0 : selectedBox < 0" @click="deleteSelected">
              {{ task === 'segment' ? '删除选中多边形' : task === 'obb' ? '删除选中旋转框' : '删除选中框' }}
            </el-button>
            <el-button size="small" :disabled="!activeImageId" @click="deleteActiveImage">删除图片</el-button>
          </div>

          <div
            ref="stageRef"
            class="ds-stage"
            :class="{ poly: task === 'segment' && tool === 'poly' }"
            @wheel.prevent="onWheel"
            @pointerdown="onStageDown"
            @pointermove="onStageMove"
            @dblclick="onStageDblClick"
          >
            <div v-if="!activeImageId" class="ds-empty">
              <p>选择左侧图片开始标注</p>
            </div>
            <div v-else ref="wrapRef" class="ds-wrap" :style="wrapStyle">
              <img :src="imageUrl" class="ds-img" draggable="false" @load="onImgLoad" @error="onImgError" />
              <template v-if="task === 'detect'">
                <div
                  v-for="(b, i) in label.boxes"
                  :key="i"
                  class="ds-box"
                  :class="{ sel: selectedBox === i }"
                  :style="boxStyle(b)"
                  @pointerdown.stop="startDrag($event, i, '')"
                >
                  <span class="ds-box-tag" :style="{ background: classColor(b.cls) }">{{ classLabel(b.cls) }} · {{ i + 1 }}</span>
                  <template v-if="selectedBox === i">
                    <span
                      v-for="h in HANDLES"
                      :key="h"
                      class="ds-handle"
                      :class="'h-' + h"
                      @pointerdown.stop="startDrag($event, i, h)"
                    ></span>
                  </template>
                </div>
              </template>
              <svg
                v-else-if="task === 'segment'"
                class="ds-svg"
                :viewBox="`0 0 ${Math.max(1, label.width)} ${Math.max(1, label.height)}`"
                preserveAspectRatio="none"
              >
                <polygon
                  v-for="(p, i) in label.polygons"
                  :key="i"
                  class="ds-poly"
                  :class="{ sel: selectedPoly === i }"
                  :points="polyPoints(p)"
                  :fill="classColor(p.cls)"
                  :stroke="classColor(p.cls)"
                  fill-opacity="0.16"
                  stroke-width="2"
                  vector-effect="non-scaling-stroke"
                  @pointerdown.stop="selectPoly(i)"
                />
                <polyline
                  v-if="polyDraft.length"
                  class="ds-poly-draft"
                  :points="draftPolyPoints"
                  stroke-width="2"
                  vector-effect="non-scaling-stroke"
                />
                <circle
                  v-for="(pt, j) in polyDraft"
                  :key="'dp' + j"
                  class="ds-poly-pt"
                  :cx="pt[0]"
                  :cy="pt[1]"
                  :r="4 / scale"
                />
                <template v-if="selectedPoly >= 0 && label.polygons[selectedPoly]">
                  <circle
                    v-for="(pt, j) in label.polygons[selectedPoly].points"
                    :key="'vp' + j"
                    class="ds-vtx"
                    :cx="pt[0]"
                    :cy="pt[1]"
                    :r="5 / scale"
                    :stroke-width="1.5 / scale"
                    @pointerdown.stop="startVertexDrag($event, selectedPoly, j)"
                  />
                </template>
              </svg>
              <template v-else-if="task === 'pose'">
                <svg
                  class="ds-svg"
                  :viewBox="`0 0 ${Math.max(1, label.width)} ${Math.max(1, label.height)}`"
                  preserveAspectRatio="none"
                >
                  <template v-for="(b, i) in label.boxes" :key="'pose' + i">
                    <polyline
                      v-if="(b.kpts || []).length >= 2"
                      class="ds-skel"
                      :points="kptPath(b.kpts)"
                      :stroke="classColor(b.cls)"
                      stroke-width="2"
                      vector-effect="non-scaling-stroke"
                    />
                    <g v-for="(k, j) in (b.kpts || [])" :key="'k' + i + '-' + j">
                      <circle
                        :cx="k[0]"
                        :cy="k[1]"
                        :r="(selectedBox === i ? 6 : 5) / scale"
                        :fill="classColor(b.cls)"
                        stroke="#101218"
                        :stroke-width="1.5 / scale"
                      />
                      <text
                        :x="k[0] + 8 / scale"
                        :y="k[1] - 8 / scale"
                        :font-size="12 / scale"
                        :fill="classColor(b.cls)"
                        class="ds-kpt-txt"
                      >{{ j + 1 }}</text>
                    </g>
                  </template>
                  <polyline
                    v-if="posePoints.length >= 2"
                    class="ds-pose-line"
                    :points="kptPath(posePoints)"
                    stroke-width="2"
                    vector-effect="non-scaling-stroke"
                  />
                  <circle
                    v-for="(pt, j) in posePoints"
                    :key="'pp' + j"
                    class="ds-pose-pt"
                    :cx="pt[0]"
                    :cy="pt[1]"
                    :r="5 / scale"
                    :stroke-width="1.5 / scale"
                  />
                </svg>
                <div
                  v-for="(b, i) in label.boxes"
                  :key="'pb' + i"
                  class="ds-box"
                  :class="{ sel: selectedBox === i }"
                  :style="boxStyle(b)"
                  @pointerdown.stop="selectPoseBox(i)"
                >
                  <span class="ds-box-tag" :style="{ background: classColor(b.cls) }">{{ classLabel(b.cls) }} · {{ i + 1 }}</span>
                </div>
                <div v-if="posePending" class="ds-box pose-pending" :style="posePendingStyle">
                  <span class="ds-box-tag" :style="{ background: classColor(posePending.cls) }">
                    {{ posePoints.length + 1 }}/{{ kptCount }} {{ kptNames[posePoints.length] || '' }}
                  </span>
                </div>
              </template>
              <svg
                v-else-if="task === 'obb'"
                class="ds-svg"
                :viewBox="`0 0 ${Math.max(1, label.width)} ${Math.max(1, label.height)}`"
                preserveAspectRatio="none"
              >
                <polygon
                  v-for="(o, i) in label.obbs"
                  :key="'ob' + i"
                  class="ds-poly ds-obb"
                  :class="{ sel: selectedObb === i }"
                  :points="obbPoints(o)"
                  :fill="classColor(o.cls)"
                  fill-opacity="0.14"
                  :stroke="classColor(o.cls)"
                  stroke-width="2"
                  vector-effect="non-scaling-stroke"
                  @pointerdown.stop="startObbMove($event, i)"
                />
                <template v-if="selectedObb >= 0 && label.obbs[selectedObb]">
                  <circle
                    v-for="(pt, j) in obbCorners(label.obbs[selectedObb])"
                    :key="'oc' + j"
                    class="ds-vtx"
                    :cx="pt[0]"
                    :cy="pt[1]"
                    :r="5 / scale"
                    :stroke-width="1.5 / scale"
                    @pointerdown.stop="startObbScale($event, selectedObb, j)"
                  />
                  <circle
                    class="ds-rot-handle"
                    :cx="obbRotateHandle(label.obbs[selectedObb])[0]"
                    :cy="obbRotateHandle(label.obbs[selectedObb])[1]"
                    :r="6 / scale"
                    :stroke-width="1.5 / scale"
                    @pointerdown.stop="startObbRotate($event, selectedObb)"
                  />
                </template>
              </svg>
              <div v-if="draftRect" class="ds-box draft" :style="draftStyle"></div>
            </div>
            <div v-if="activeImageId" class="ds-page">{{ imageIndex + 1 }} / {{ images.length }}</div>
            <div v-if="saving" class="ds-saving">保存中…</div>
          </div>
          <div class="ds-hints">
            <template v-if="task === 'segment'">
              <span>A / D 切换图片</span>
              <span>点击添加顶点 · 双击 / 回车闭合</span>
              <span>Esc 取消当前多边形</span>
              <span>1–9 选择类别</span>
              <span>Delete 删除选中多边形 · 选中后拖拽顶点</span>
            </template>
            <template v-else-if="task === 'pose'">
              <span>A / D 切换图片</span>
              <span>拖拽画框 → 依次点击 {{ kptCount }} 个关键点（{{ kptNames.join(' → ') }}）</span>
              <span>1–9 选择类别</span>
              <span>Delete 删除选中目标 · Esc 取消未完成</span>
            </template>
            <template v-else-if="task === 'obb'">
              <span>A / D 切换图片</span>
              <span>空白处拖拽画旋转框</span>
              <span>拖动框移动 · 拖角点缩放 · 拖上方圆点旋转</span>
              <span>1–9 选择类别 · Delete 删除</span>
            </template>
            <template v-else>
              <span>A / D 切换图片</span>
              <span>1–9 选择类别</span>
              <span>Delete 删除选中框</span>
              <span>滚轮缩放 · 空白处拖拽画框</span>
            </template>
          </div>
        </template>
      </section>

      <aside class="ds-side ds-right">
        <div class="ds-side-hd"><span>类别</span><span class="mut">{{ classes.length }}</span></div>
        <div class="ds-classes">
          <div
            v-for="(c, i) in classes"
            :key="i"
            class="ds-class"
            :class="{ on: activeClassIdx === i }"
            @click="onClassPick(i)"
          >
            <span class="dot" :style="{ background: classColor(i) }"></span>
            <span class="idx">{{ i + 1 }}</span>
            <span class="nm" @dblclick.stop="renameClass(i)">{{ c }}</span>
            <el-button text size="small" class="mini-btn" :icon="EditPen" @click.stop="renameClass(i)" />
            <el-button text size="small" class="mini-btn del" :icon="Delete" @click.stop="removeClass(i)" />
          </div>
          <div v-if="!classes.length" class="ds-empty-small">
            {{ task === 'classify' ? '还没有类别，添加后即可给图片打标' : task === 'segment' ? '还没有类别，添加后才能在画布上画多边形' : '还没有类别，添加后才能在画布上画框' }}
          </div>
        </div>
        <div class="ds-add-class">
          <el-input v-model="newClass" size="small" placeholder="类别名，如 划痕" @keyup.enter="addClass" />
          <el-button size="small" :icon="Plus" @click="addClass">添加</el-button>
        </div>

        <div class="ds-side-hd" style="margin-top: 10px">
          <span>{{ task === 'segment' ? '本图多边形' : task === 'obb' ? '本图旋转框' : task === 'pose' ? '本图姿态' : task === 'classify' ? '本图类别' : '本图标注' }}</span>
          <span class="mut">{{ task === 'obb' ? label.obbs.length : task === 'segment' ? label.polygons.length : task === 'classify' ? (label.classId >= 0 ? 1 : 0) : label.boxes.length }}</span>
        </div>
        <div v-if="task === 'classify'" class="ds-boxes">
          <div class="ds-cls-cur" :class="{ on: label.classId >= 0 }">
            <span class="dot" :style="{ background: label.classId >= 0 ? classColor(label.classId) : '#3a4150' }"></span>
            <span class="nm">{{ label.classId >= 0 ? classLabel(label.classId) : '未标注' }}</span>
          </div>
          <div class="ds-empty-small">点击上方类别或按 1–9 直接标注，按 0 清除</div>
        </div>
        <div v-else-if="task === 'segment'" class="ds-boxes">
          <div
            v-for="(p, i) in label.polygons"
            :key="i"
            class="ds-box-item"
            :class="{ on: selectedPoly === i }"
            @click="selectPoly(selectedPoly === i ? -1 : i)"
          >
            <span class="dot" :style="{ background: classColor(p.cls) }"></span>
            <span class="nm">多边形 {{ i + 1 }} · {{ classLabel(p.cls) }}</span>
            <span class="mut coords">{{ Math.round(polyArea(p)) }}px²</span>
          </div>
          <div v-if="!label.polygons.length" class="ds-empty-small">当前图片还没有多边形，在画布上逐点点击，双击或回车闭合</div>
        </div>
        <div v-else-if="task === 'obb'" class="ds-boxes">
          <div
            v-for="(o, i) in label.obbs"
            :key="i"
            class="ds-box-item"
            :class="{ on: selectedObb === i }"
            @click="selectedObb = selectedObb === i ? -1 : i"
          >
            <span class="dot" :style="{ background: classColor(o.cls) }"></span>
            <span class="nm">旋转框 {{ i + 1 }} · {{ classLabel(o.cls) }}</span>
            <span class="mut coords">{{ Math.round(o.w) }}×{{ Math.round(o.h) }} · {{ Math.round(o.angle) }}°</span>
          </div>
          <div v-if="!label.obbs.length" class="ds-empty-small">当前图片还没有旋转框，在画布空白处拖拽创建；选中可拖角点缩放、拖上方圆点旋转</div>
        </div>
        <div v-else-if="task === 'pose'" class="ds-boxes">
          <div
            v-for="(b, i) in label.boxes"
            :key="i"
            class="ds-box-item"
            :class="{ on: selectedBox === i }"
            @click="selectPoseBox(selectedBox === i ? -1 : i)"
          >
            <span class="dot" :style="{ background: classColor(b.cls) }"></span>
            <span class="nm">目标 {{ i + 1 }} · {{ classLabel(b.cls) }}</span>
            <span class="mut coords">{{ (b.kpts || []).length }}/{{ kptCount }} 点</span>
          </div>
          <div v-if="posePending" class="ds-empty-small">正在点关键点：{{ posePoints.length }}/{{ kptCount }}（{{ kptNames[posePoints.length] || '' }}）</div>
          <div v-else-if="!label.boxes.length" class="ds-empty-small">拖拽画框后依次点击 {{ kptCount }} 个关键点：{{ kptNames.join('、') }}</div>
        </div>
        <div v-else class="ds-boxes">
          <div
            v-for="(b, i) in label.boxes"
            :key="i"
            class="ds-box-item"
            :class="{ on: selectedBox === i }"
            @click="selectedBox = selectedBox === i ? -1 : i"
          >
            <span class="dot" :style="{ background: classColor(b.cls) }"></span>
            <span class="nm">框 {{ i + 1 }} · {{ classLabel(b.cls) }}</span>
            <span class="mut coords">{{ Math.round(b.w) }}×{{ Math.round(b.h) }}</span>
          </div>
          <div v-if="!label.boxes.length" class="ds-empty-small">当前图片还没有标注框</div>
        </div>

        <div class="ds-split">
          <div class="ds-side-hd"><span>训练集划分</span></div>
          <div class="ds-split-info">
            <span>train {{ trainCount }}</span>
            <span>val {{ valCount }}</span>
            <span class="mut">按 80 / 20 自动切分</span>
          </div>
        </div>
      </aside>
    </div>

    <el-dialog v-model="createDlg" title="新建数据集" width="460px" align-center append-to-body>
      <div class="ds-create-form">
        <label>名称</label>
        <el-input v-model="newDsName" size="small" placeholder="数据集名称" @keyup.enter="createDataset" />
        <label>任务类型</label>
        <div class="ds-task-opts">
          <div
            v-for="opt in [
              { value: 'detect', label: '目标检测 detect', desc: '画矩形框：缺陷 / 物体位置与类别' },
              { value: 'classify', label: '整图分类 classify', desc: '整张图选类别：OK/NG、正反面等' },
              { value: 'segment', label: '实例分割 segment', desc: '画多边形：缺陷轮廓与面积' },
              { value: 'pose', label: '姿态关键点 pose', desc: '框 + 关键点：拨杆角度、位置关系' },
              { value: 'obb', label: '旋转框 OBB', desc: '带角度的旋转框：斜放工件 / 标签' }
            ]"
            :key="opt.value"
            class="ds-task-opt"
            :class="{ on: newDsTask === opt.value }"
            @click="newDsTask = opt.value"
          >
            <div class="nm">{{ opt.label }}</div>
            <div class="desc">{{ opt.desc }}</div>
          </div>
        </div>
        <template v-if="newDsTask === 'pose'">
          <label>关键点名称（按点击顺序，逗号分隔）</label>
          <el-input v-model="newDsKpts" size="small" placeholder="轴心,杆端,基准点" />
        </template>
        <div class="ds-create-tip">任务类型创建后不可修改；训练与推理会自动匹配对应模型。</div>
      </div>
      <template #footer>
        <el-button size="small" @click="createDlg = false">取消</el-button>
        <el-button size="small" type="primary" @click="createDataset">创建</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="demoDlg" title="示例数据（软件自动生成）" width="600px" align-center append-to-body>
      <p class="ds-demo-tip">
        五个示例数据集各含 5 类场景，由后端 OpenCV 自动绘制：训练数据与使用示例的测试样本同源；
        已存在且完整的数据集会自动跳过，删除后可在此恢复。训练一次即可支撑该类型全部 5 个示例。
      </p>
      <div v-for="d in (demoCatalog && demoCatalog.datasets) || []" :key="d.key" class="ds-demo-row">
        <span class="ds-demo-name">{{ d.name }}</span>
        <span class="ds-task-badge" :class="'t-' + d.task">{{ TASK_LABEL[d.task] || d.task }}</span>
        <span class="ds-demo-stat" :class="{ ok: d.complete }">
          {{ d.exists ? (d.complete ? `${d.imageCount}/${d.count} 已就绪` : `${d.imageCount}/${d.count} 不完整`) : `${d.count} 张待生成` }}
        </span>
        <span class="ds-demo-model">{{ d.modelName }}</span>
      </div>
      <div v-if="demoProgress && demoProgress.running" class="ds-demo-progress">
        <el-progress :percentage="demoProgress.percent || 0" :stroke-width="10" />
        <p class="ds-demo-stage">{{ demoProgress.stage }}（{{ demoProgress.done }}/{{ demoProgress.total }}）</p>
      </div>
      <template #footer>
        <el-button size="small" @click="demoDlg = false">关闭</el-button>
        <el-button size="small" :disabled="demoGenLoading" @click="generateDemoData(false)">生成缺失项</el-button>
        <el-button size="small" type="warning" plain :loading="demoGenLoading" @click="generateDemoData(true)">全部重新生成</el-button>
      </template>
    </el-dialog>

    <TrainDialog
      v-model="trainDlg"
      :dataset="detail"
      :active-image="activeImage"
      @use-model="onUseModel"
      @done="onTrained"
    />
  </div>
</template>

<style scoped>
.ds-workspace {
  flex: 1; min-width: 0; height: 100%; display: flex; flex-direction: column;
  background: #101218; overflow: hidden; color: #c6cddb; font-size: 12px;
}
.ds-bar {
  flex: none; display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  padding: 8px 12px; background: #171a21; border-bottom: 1px solid #262b36;
}
.ds-label { font-size: 11px; color: #8b93a3; }
.ds-stats { font-size: 11px; color: #8b93a3; margin-left: 4px; }
.ds-spacer { flex: 1; }
.ds-main { flex: 1; min-height: 0; display: flex; gap: 8px; padding: 8px; }
.ds-side {
  flex: none; display: flex; flex-direction: column; gap: 6px;
  background: #171a21; border: 1px solid #262b36; border-radius: 8px; padding: 8px;
  min-height: 0;
}
.ds-images { width: 186px; }
.ds-right { width: 214px; overflow: auto; }
.ds-side-hd { display: flex; align-items: center; justify-content: space-between; font-size: 11px; color: #aeb6c6; }
.ds-side-hd .mut { color: #6f7889; }
.ds-filter { display: flex; gap: 4px; }
.ds-filter .chip {
  font-size: 11px; padding: 1px 7px; border-radius: 5px; cursor: pointer; color: #8b93a3;
  border: 1px solid #2e3440;
}
.ds-filter .chip.on { color: #4a9eff; border-color: #35527a; background: #16283f; }
.ds-img-list { flex: 1; min-height: 0; overflow: auto; display: flex; flex-direction: column; gap: 3px; }
.ds-img-item {
  display: flex; gap: 6px; align-items: center; padding: 4px; border-radius: 6px; cursor: pointer;
  border: 1px solid transparent;
}
.ds-img-item:hover { background: #1b1f28; }
.ds-img-item.on { background: #16283f; border-color: #2e4a6e; }
.ds-img-item img { width: 30px; height: 30px; border-radius: 4px; object-fit: cover; background: #0f1117; flex: none; }
.ds-img-meta { min-width: 0; }
.ds-img-meta .nm { font-size: 11px; color: #c6cddb; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ds-img-meta .sub { font-size: 10.5px; color: #6f7889; margin-top: 1px; }
.ds-side-ft { font-size: 10.5px; color: #5b6474; }
.ds-center { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.ds-toolbar {
  flex: none; display: flex; align-items: center; gap: 6px; padding: 6px 8px;
  background: #171a21; border: 1px solid #262b36; border-radius: 8px;
}
.ds-tb-sep { width: 1px; height: 16px; background: #2e3440; margin: 0 2px; }
.ds-zoom { font-size: 11px; color: #aeb6c6; min-width: 38px; text-align: center; font-variant-numeric: tabular-nums; }
.ds-stage {
  position: relative; flex: 1; min-height: 0; overflow: auto; border-radius: 8px;
  background: #0f1117; border: 1px solid #262b36; padding: 16px;
  display: flex; align-items: flex-start; justify-content: flex-start;
}
.ds-wrap { position: relative; margin: auto; flex: none; user-select: none; }
.ds-img { display: block; width: 100%; height: 100%; pointer-events: none; border-radius: 2px; }
.ds-box {
  position: absolute; border: 1.5px solid #f56c6c; box-sizing: border-box;
  cursor: move; pointer-events: auto;
}
.ds-box.sel { border-width: 2px; box-shadow: 0 0 0 1px rgba(74, 158, 255, .55); }
.ds-box.draft { border: 1.5px dashed #4a9eff; background: rgba(74, 158, 255, .08); pointer-events: none; }
.ds-box-tag {
  position: absolute; left: -1px; top: -20px; height: 18px; line-height: 18px; padding: 0 5px;
  font-size: 10.5px; color: #101218; border-radius: 3px 3px 3px 0; white-space: nowrap;
  pointer-events: none; font-weight: 500;
}
.ds-handle {
  position: absolute; width: 9px; height: 9px; background: #101218; border: 1.5px solid #4a9eff;
  border-radius: 2px; transform: translate(-50%, -50%); pointer-events: auto;
}
.h-nw { left: 0; top: 0; cursor: nwse-resize; }
.h-n { left: 50%; top: 0; cursor: ns-resize; }
.h-ne { left: 100%; top: 0; cursor: nesw-resize; }
.h-e { left: 100%; top: 50%; cursor: ew-resize; }
.h-se { left: 100%; top: 100%; cursor: nwse-resize; }
.h-s { left: 50%; top: 100%; cursor: ns-resize; }
.h-sw { left: 0; top: 100%; cursor: nesw-resize; }
.h-w { left: 0; top: 50%; cursor: ew-resize; }
.ds-page {
  position: absolute; right: 12px; bottom: 10px; font-size: 11px; color: #aeb6c6;
  background: rgba(16, 18, 24, .86); border: 1px solid #2a2f3a; border-radius: 4px; padding: 1px 7px;
}
.ds-saving {
  position: absolute; left: 12px; bottom: 10px; font-size: 11px; color: #aeb6c6;
  background: rgba(16, 18, 24, .86); border: 1px solid #2a2f3a; border-radius: 4px; padding: 1px 7px;
}
.ds-hints { flex: none; display: flex; gap: 14px; flex-wrap: wrap; font-size: 11px; color: #6f7889; padding: 0 2px; }
.ds-empty-small { font-size: 11px; color: #6f7889; line-height: 1.7; padding: 6px 2px; }
.ds-empty {
  position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 6px; color: #6f7889; font-size: 12px; text-align: center; padding: 0 24px;
}
.ds-empty-main { position: static; flex: 1; }
.ds-empty .sub { color: #5b6474; font-size: 11.5px; margin: 0; }
.ds-empty p { margin: 0; }
.ds-empty .el-icon { font-size: 30px; color: #39414f; }
.ds-classes { display: flex; flex-direction: column; gap: 2px; max-height: 160px; overflow: auto; }
.ds-class {
  display: flex; align-items: center; gap: 5px; padding: 3px 5px; border-radius: 5px; cursor: pointer;
  border: 1px solid transparent;
}
.ds-class.on { background: #16283f; border-color: #2e4a6e; }
.ds-class .dot { width: 9px; height: 9px; border-radius: 2px; flex: none; }
.ds-class .idx { font-size: 10.5px; color: #6f7889; width: 12px; flex: none; }
.ds-class .nm { flex: 1; min-width: 0; font-size: 11.5px; color: #c6cddb; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ds-class .mini-btn { padding: 2px; height: 20px; width: 20px; color: #8b93a3; }
.ds-class .mini-btn:hover { color: #4a9eff; }
.ds-class .mini-btn.del:hover { color: #f56c6c; }
.ds-add-class { display: flex; gap: 4px; align-items: center; }
.ds-add-class .el-input { flex: 1; }
.ds-boxes { display: flex; flex-direction: column; gap: 2px; max-height: 170px; overflow: auto; }
.ds-box-item {
  display: flex; align-items: center; gap: 5px; padding: 3px 5px; border-radius: 5px; cursor: pointer;
  background: #1b1f28; border: 1px solid transparent;
}
.ds-box-item.on { border-color: #35527a; background: #1b2637; }
.ds-box-item .dot { width: 7px; height: 7px; border-radius: 2px; flex: none; }
.ds-box-item .nm { font-size: 11px; color: #c6cddb; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ds-box-item .coords { font-size: 10.5px; color: #6f7889; }
.ds-split { margin-top: auto; display: flex; flex-direction: column; gap: 4px; border-top: 1px solid #262b36; padding-top: 6px; }
.ds-split-info { display: flex; gap: 10px; font-size: 11px; color: #aeb6c6; flex-wrap: wrap; }
.ds-split-info .mut { color: #6f7889; }
.ds-task-badge {
  font-size: 10.5px; padding: 1px 7px; border-radius: 10px; margin-left: 4px;
  color: #a78bfa; border: 1px solid #3f3566; background: #1d1930;
}
.ds-task-badge.t-classify { color: #3ddc97; border-color: #275444; background: #12251f; }
.ds-task-badge.t-segment { color: #4a9eff; border-color: #2a4a72; background: #142238; }
.ds-task-badge.t-pose { color: #f5a524; border-color: #5c4520; background: #2a2113; }
.ds-task-badge.t-obb { color: #22d3ee; border-color: #1c4a55; background: #102329; }
.ds-tip { font-size: 11px; color: #8b93a3; }
.is-classify .ds-cls-stage {
  align-items: center; justify-content: center; flex-direction: column; gap: 12px; padding: 16px;
  overflow: hidden;
}
.ds-cls-img {
  max-width: 100%; max-height: calc(100% - 66px); object-fit: contain; border-radius: 4px;
  background: #0b0d12; display: block;
}
.ds-cls-bar { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
.ds-cls-btn {
  display: inline-flex; align-items: center; gap: 6px; padding: 5px 14px; border-radius: 6px;
  background: #1b1f28; border: 1px solid #2e3440; color: #c6cddb; font-size: 12px; cursor: pointer;
  font-family: inherit;
}
.ds-cls-btn:hover { border-color: #4a5a75; }
.ds-cls-btn.on { background: #16283f; font-weight: 500; }
.ds-cls-btn .dot { width: 9px; height: 9px; border-radius: 2px; }
.ds-cls-btn.clear { color: #8b93a3; }
.ds-cls-cur {
  display: flex; align-items: center; gap: 6px; padding: 5px 8px; border-radius: 6px;
  background: #1b1f28; border: 1px solid #2e3440; font-size: 12px;
}
.ds-cls-cur.on { border-color: #35527a; background: #16283f; color: #e8eaf0; }
.ds-cls-cur .dot { width: 9px; height: 9px; border-radius: 2px; flex: none; }
.ds-stage.poly { cursor: crosshair; }
.ds-svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
.ds-svg .ds-poly { pointer-events: auto; cursor: pointer; }
.ds-svg .ds-poly.sel { fill-opacity: 0.3; stroke-width: 3; }
.ds-svg .ds-poly-draft { fill: none; stroke: #4a9eff; stroke-dasharray: 6 4; pointer-events: none; }
.ds-svg .ds-poly-pt { fill: #4a9eff; pointer-events: none; }
.ds-svg .ds-vtx { fill: #101218; stroke: #4a9eff; pointer-events: auto; cursor: move; }
.ds-svg .ds-poly.ds-obb { pointer-events: auto; cursor: move; }
.ds-svg .ds-skel { fill: none; pointer-events: none; opacity: .9; }
.ds-svg .ds-kpt-txt { pointer-events: none; font-weight: 600; }
.ds-svg .ds-pose-line { fill: none; stroke: #f5a524; stroke-dasharray: 6 4; pointer-events: none; }
.ds-svg .ds-pose-pt { fill: #f5a524; pointer-events: none; }
.ds-svg .ds-rot-handle { fill: #101218; stroke: #22d3ee; pointer-events: auto; cursor: grab; }
.ds-box.pose-pending { border-style: dashed; border-color: #f5a524; pointer-events: none; }
.ds-tip.pose-tip { color: #f5a524; display: inline-flex; align-items: center; gap: 4px; }
.ds-create-form { display: flex; flex-direction: column; gap: 8px; font-size: 12px; }
.ds-create-form > label { font-size: 11.5px; color: #8b93a3; }
.ds-task-opts { display: flex; flex-direction: column; gap: 6px; }
.ds-task-opt {
  padding: 8px 10px; border: 1px solid #2e3440; border-radius: 6px; cursor: pointer;
  background: #1b1f28; display: flex; flex-direction: column; gap: 2px;
}
.ds-task-opt:hover { border-color: #4a5a75; }
.ds-task-opt.on { border-color: #4a9eff; background: #16283f; }
.ds-task-opt .nm { font-size: 12px; color: #e8eaf0; }
.ds-task-opt .desc { font-size: 11px; color: #8b93a3; }
.ds-create-tip { font-size: 11px; color: #6f7889; line-height: 1.6; }

/* 示例数据弹窗 */
.ds-demo-tip { margin: 0 0 10px; font-size: 12px; color: #8b93a3; line-height: 1.65; }
.ds-demo-row {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 6px 8px; border-radius: 6px; background: #171b23; border: 1px solid #232936;
  margin-bottom: 6px;
}
.ds-demo-name { font-size: 12px; color: #e8eaf0; font-weight: 600; }
.ds-demo-stat { font-size: 11px; color: #f5a524; }
.ds-demo-stat.ok { color: #3ddc97; }
.ds-demo-model { font-size: 10.5px; color: #6f7889; margin-left: auto; }
.ds-demo-progress { margin-top: 10px; }
.ds-demo-stage { margin: 8px 0 0; font-size: 11.5px; color: #aeb6c6; }
</style>
