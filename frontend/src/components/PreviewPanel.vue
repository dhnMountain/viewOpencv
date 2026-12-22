<script setup>
import { onMounted, onBeforeUnmount, ref, computed, nextTick, watch } from 'vue'
import { Crop, Refresh, ZoomIn, ZoomOut, FullScreen, CircleCheck, CircleClose, View } from '@element-plus/icons-vue'
import { state, nodes, previewNodeId, canvasApi } from '../store'
import { api } from '../api'
import { drawMatchOverlay } from '../matchOverlay'
import { ElMessage } from 'element-plus'

const emit = defineEmits(['crop'])

const stage = ref(null)
const cv = ref(null)
const ov = ref(null)
const edgeCv = ref(null)
const matchCv = ref(null)     // 中间节点预览时的匹配结果叠加（前端绘制，不写回管线）
const roiCv = ref(null)      // 屏幕坐标 ROI 边框
const cropCv = ref(null)     // 屏幕坐标框选矩形
const hasFrame = ref(false)
const showEdges = ref(false)   // 手动边缘预览
const dragging = ref(false)
const roiPolyPoints = ref([])   // 多边形搜索区绘制中（图像像素坐标）
const zoom = ref(1)          // 预览缩放倍率（仅显示，不改变画布原始像素）
const pan = ref({ x: 0, y: 0 })   // 平移偏移（屏幕像素，缩放后）
const panning = ref(false)
const refreshing = ref(false)
const cursor = ref(null)     // 鼠标在图像上的像素坐标
const live = computed(() => !!(state.source && state.source.playing))
// 框选搜索 ROI 时自动打开边缘，便于确认 ROI 是否覆盖到有效轮廓；
// 之后保持显示，可用工具栏“眼睛”按钮随时关闭。
const edgeActive = computed(() => hasFrame.value && showEdges.value)

// 当前选中的轮廓匹配节点如果设置了矩形搜索 ROI，就在预览上持续画出边界，
// 放大后仍能看出搜索范围。测量工具使用 rois（多矩形），轮廓匹配使用 roiShapes。
const CONTOUR_OPS = new Set(['contour_match', 'feature_match', 'target_locate', 'fast_match', 'high_precision_match'])
const ROI_TOOL_OPS = new Set(['gray_area', 'color_area', 'gray_compare', 'color_presence', 'blob_count', 'color_sequence', 'parallel_line_measure'])
const CALIPER_OPS = new Set(['width_measure', 'spacing_measure'])
const selectedRoiNode = computed(() => {
  const n = nodes.value.find(x => x.id === state.selectedId)
  if (!n || n.type === 'source' || !n.data) return null
  return (CONTOUR_OPS.has(n.data.op) || ROI_TOOL_OPS.has(n.data.op)) ? n : null
})
const roiParamKey = computed(() => {
  const n = selectedRoiNode.value
  if (!n) return ''
  return ROI_TOOL_OPS.has(n.data.op) ? 'rois' : 'roiShapes'
})
const roiShapes = computed(() => {
  const n = selectedRoiNode.value
  if (!n || !roiParamKey.value) return []
  try {
    const arr = JSON.parse((n.data.params || {})[roiParamKey.value] || '[]')
    return Array.isArray(arr) ? arr : []
  } catch (e) {
    return []
  }
})
// 搜索区图形编辑：编辑时用本地副本，拖动结束再回写节点参数，避免每帧触发后端
const roiEditShapes = ref([])
const roiDrag = ref(null)
const displayShapes = computed(() => state.editingRoi ? roiEditShapes.value : roiShapes.value)
watch(() => state.editingRoi, v => {
  if (v) {
    try { roiEditShapes.value = JSON.parse(JSON.stringify(roiShapes.value)) }
    catch (e) { roiEditShapes.value = [] }
  } else {
    roiEditShapes.value = []
    state.roiSelected = -1
    roiDrag.value = null
  }
  nextTick(drawRoi)
})
watch(() => state.selectedId, () => {
  if (state.editingRoi) state.editingRoi = false
})

function commitRoiEdit() {
  const n = nodes.value.find(x => x.id === state.selectedId)
  if (n && n.data && n.data.onParam && roiParamKey.value)
    n.data.onParam({ [roiParamKey.value]: JSON.stringify(roiEditShapes.value) })
}

function shapeHitTest(sh, x, y, c) {
  if (!sh || !c) return false
  const W = c.width, H = c.height, S = Math.min(W, H)
  if (sh.type === 'rect') {
    const x0 = Number(sh.x || 0) * W, y0 = Number(sh.y || 0) * H
    const w = Number(sh.w || 0) * W, h = Number(sh.h || 0) * H
    return x >= x0 && x <= x0 + w && y >= y0 && y <= y0 + h
  }
  if (sh.type === 'circle') {
    const cx = Number(sh.cx || 0) * W, cy = Number(sh.cy || 0) * H
    const r = Number(sh.r || 0) * S
    return Math.hypot(x - cx, y - cy) <= r
  }
  if (sh.type === 'polygon' && Array.isArray(sh.points) && sh.points.length >= 3) {
    let inside = false
    const pts = sh.points.map(([nx, ny]) => [Number(nx) * W, Number(ny) * H])
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j]
      if (((yi > y) !== (yj > y)) &&
          (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) inside = !inside
    }
    return inside
  }
  return false
}

const clamp01 = v => Math.max(0, Math.min(1, v))

const roiRect = computed(() => {
  if (roiShapes.value.length) return null
  const n = selectedRoiNode.value
  if (!n || !CONTOUR_OPS.has(n.data.op)) return null
  const p = n.data.params || {}
  // 预览的是中间节点且尺寸/坐标系和源图不同（如位置修正的摆正图）时，
  // 源图百分比 ROI 不再适用，隐藏边框避免误读
  const st = state.stats
  if (st && st.width && st.height && st.srcWidth && st.srcHeight &&
      (st.width !== st.srcWidth || st.height !== st.srcHeight)) return null
  if ((p.searchMode || 'roi') === 'full') return null
  const x = Number(p.roiX ?? 0)
  const y = Number(p.roiY ?? 0)
  const w = Number(p.roiW ?? 100)
  const h = Number(p.roiH ?? 100)
  if (![x, y, w, h].every(Number.isFinite)) return null
  if (x <= 0 && y <= 0 && w >= 100 && h >= 100) return null
  return { x, y, w, h }
})

// ---- 预览输出节点：查看中间结果，不改变管线终点 ----
const viewNodes = computed(() => nodes.value
  .filter(n => n.type !== 'source' && n.data && n.data.op)
  .map(n => {
    const op = (state.operators || []).find(o => o.op === n.data.op)
    const title = (op && op.title) || n.data.op
    return { id: n.id, title, label: `${n.id} · ${title}` }
  }))

const matchPreviewNode = computed(() => {
  if (!previewNodeId.value) return null
  const n = nodes.value.find(x => x.id === previewNodeId.value)
  if (!n || n.type === 'source' || !n.data || !CONTOUR_OPS.has(n.data.op)) return null
  // 后端已开启绘制时无需重复叠加；仅在 draw=false 的中间预览中补画识别结果
  if (!n.data.params || n.data.params.draw !== false) return null
  return n
})

const matchPreviewItems = computed(() => {
  if (!matchPreviewNode.value || !state.stats || !Array.isArray(state.stats.nodes)) return []
  const st = state.stats.nodes.find(n => n.id === matchPreviewNode.value.id)
  return st && st.stats && Array.isArray(st.stats.items) ? st.stats.items : []
})

const matchOverlayActive = computed(() =>
  hasFrame.value && !!matchPreviewNode.value && matchPreviewItems.value.length > 0)

const ZOOM_MIN = 0.5
const ZOOM_MAX = 32
const ZOOM_STEP = 0.25

let ws = null
let retry = null
let start = null
let panStart = null
let disposed = false   // 卸载后 ws.close() 仍会异步触发 onclose，防止僵尸重连

const statsLine = computed(() => {
  const s = state.stats
  if (!s || !s.width) return ''
  return `帧 ${s.frameId} · ${s.width}×${s.height} · ${(s.totalMs || 0).toFixed(1)}ms`
})

// 命中结果：从统计里挑出有 hit 字段的算子节点，配上中文名与细节
const hitItems = computed(() => {
  const nodes = (state.stats && state.stats.nodes) || []
  return nodes.filter(n => n.stats && n.stats.hit !== undefined).map(n => {
    const op = (state.operators || []).find(o => o.op === n.op)
    const s = n.stats
    let detail = ''
    if (s.best !== undefined) {
      detail = `最高 ${Number(s.best).toFixed(2)}`
      if (['yolo_detect', 'yolo_seg', 'yolo_pose', 'yolo_obb'].includes(n.op) && s.count !== undefined) detail = `${s.count} 处 · ` + detail
      if (n.op === 'yolo_seg' && s.maxAreaRatio !== undefined) detail += ` · 占比 ${(s.maxAreaRatio * 100).toFixed(1)}%`
      if (n.op === 'yolo_seg' && s.boxes && s.boxes[0] && s.boxes[0].angle !== undefined) detail += ` · 角度 ${Number(s.boxes[0].angle).toFixed(1)}°`
      if (n.op === 'yolo_pose' && s.angle !== undefined) detail += ` · 角度 ${Number(s.angle).toFixed(1)}°`
      if (n.op === 'yolo_obb' && s.boxes && s.boxes[0] && s.boxes[0].angle !== undefined) detail += ` · ${Number(s.boxes[0].angle).toFixed(0)}°`
      if (n.op === 'yolo_detect' && s.boxes && s.boxes[0]) {
        detail += ` · #1 X ${Math.round(Number(s.boxes[0].cx || 0))} Y ${Math.round(Number(s.boxes[0].cy || 0))}`
        if (s.boxes[0].angle !== undefined) detail += ` · 角度 ${Number(s.boxes[0].angle).toFixed(1)}°`
      }
      if (n.op === 'template_match' && s.items && s.items[0] && s.items[0].angle !== undefined)
        detail += ` · #1 (${Math.round(s.items[0].cx)},${Math.round(s.items[0].cy)}) ${Number(s.items[0].angle).toFixed(1)}°`
      if (s.timeout) detail += ' · 超时，结果不完整'
      const cov = s.items && s.items[0] && s.items[0].coverage
      if (cov !== undefined) detail += ` · 覆盖 ${Math.round(cov * 100)}%`
    }
    else if (s.inliers !== undefined) detail = `内点 ${s.inliers}/${s.matched ?? 0}`
    else if (s.class !== undefined) detail = `${s.class} · ${(Number(s.confidence || 0) * 100).toFixed(1)}%`
    else if (s.hitRatio !== undefined) detail = `占比 ${(s.hitRatio * 100).toFixed(1)}%`
    else if (s.psnr !== undefined) detail = `${Number(s.psnr).toFixed(1)} dB`
    else if (s.ssim !== undefined) detail = Number(s.ssim).toFixed(4)
    else if (s.hamming !== undefined) detail = `距离 ${s.hamming}/64`
    else if (s.score !== undefined) detail = Number(s.score).toFixed(3)
    return { id: n.id, name: (op && op.title) || n.op, hit: !!s.hit, detail, error: s.error || '' }
  })
})

// 平移范围：缩放后图像超出预览框的部分，按 transform-origin:center 双向各占一半
function clampPan(x, y) {
  const st = stage.value
  const frame = cv.value && cv.value.parentElement
  if (!st || !frame || !hasFrame.value) return { x: 0, y: 0 }
  const availW = st.clientWidth - 16   // .pv-stage 左右 padding 各 8px
  const availH = st.clientHeight - 16
  const maxX = Math.max(0, (frame.clientWidth * zoom.value - availW) / 2)
  const maxY = Math.max(0, (frame.clientHeight * zoom.value - availH) / 2)
  return {
    x: Math.min(maxX, Math.max(-maxX, x)),
    y: Math.min(maxY, Math.max(-maxY, y))
  }
}

function zoomStepFor(z) {
  if (z < 2) return ZOOM_STEP
  if (z < 8) return 0.5
  if (z < 16) return 1
  return 2
}

function setZoom(v) {
  zoom.value = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(v * 100) / 100))
  pan.value = clampPan(pan.value.x, pan.value.y)
}

// 以鼠标位置为中心缩放：放大后光标下方的目标不会跑出视野
function setZoomAt(v, clientX, clientY) {
  const z1 = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(v * 100) / 100))
  const z0 = zoom.value
  if (Math.abs(z1 - z0) < 1e-6) return
  const st = stage.value
  if (!st) { setZoom(z1); return }
  const r = st.getBoundingClientRect()
  const ux = clientX - (r.left + r.width / 2)
  const uy = clientY - (r.top + r.height / 2)
  const px = pan.value.x + (1 - z1 / z0) * (ux - pan.value.x)
  const py = pan.value.y + (1 - z1 / z0) * (uy - pan.value.y)
  zoom.value = z1
  pan.value = clampPan(px, py)
}

function zoomBy(delta) { setZoom(zoom.value + delta) }
function zoomFit() { zoom.value = 1; pan.value = { x: 0, y: 0 } }

// 1:1：屏幕像素与源图像像素一致，便于观察 100px 左右的小目标
function zoomNative() {
  const c = cv.value
  if (!c || !c.clientWidth) return
  setZoom(c.width / c.clientWidth)
  pan.value = { x: 0, y: 0 }
}

function onWheel(e) {
  if (!hasFrame.value) return
  e.preventDefault()
  const step = zoomStepFor(zoom.value)
  setZoomAt(zoom.value + (e.deltaY < 0 ? step : -step), e.clientX, e.clientY)
}

/* ---------- 拖拽平移（框选模式下让位给框选） ---------- */
function onStageDown(e) {
  if (state.editingRoi || state.cropping || !hasFrame.value || e.button !== 0) return
  panning.value = true
  panStart = { x: e.clientX, y: e.clientY, px: pan.value.x, py: pan.value.y }
  window.addEventListener('mousemove', onStageMove)
  window.addEventListener('mouseup', onStageUp)
  e.preventDefault()
}

function onStageMove(e) {
  if (!panning.value || !panStart) return
  pan.value = clampPan(
    panStart.px + (e.clientX - panStart.x),
    panStart.py + (e.clientY - panStart.y)
  )
}

function onStageUp() {
  if (!panning.value) return
  panning.value = false
  panStart = null
  window.removeEventListener('mousemove', onStageMove)
  window.removeEventListener('mouseup', onStageUp)
}

async function refresh() {
  if (refreshing.value) return
  refreshing.value = true
  try {
    await api.post('/api/source/control', { action: 'reprocess' })
    state.source = await api.get('/api/source/state')
    ElMessage.success('已刷新预览')
  } catch (err) {
    ElMessage.error('刷新失败: ' + err.message)
  } finally {
    refreshing.value = false
  }
}

async function onViewNodeChange(id) {
  previewNodeId.value = id || ''
  try {
    // previewNode 跟着 graph 一起下发给后端，再强制推一帧立即生效
    if (canvasApi.syncNow) await canvasApi.syncNow()
    await api.post('/api/source/control', { action: 'reprocess' })
  } catch (err) {
    ElMessage.error('切换预览节点失败: ' + err.message)
  }
}

function wsUrl() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  const host = import.meta.env.DEV ? '127.0.0.1:8848' : location.host
  return `${proto}://${host}/ws`
}

function connect() {
  if (disposed) return
  try { ws = new WebSocket(wsUrl()) } catch { return }
  ws.binaryType = 'arraybuffer'
  ws.onopen = () => { state.connected = true }
  ws.onclose = () => {
    state.connected = false
    if (!disposed) retry = setTimeout(connect, 1200)
  }
  ws.onerror = () => { try { ws.close() } catch (e) {} }
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      try { state.stats = JSON.parse(ev.data) } catch (e) {}
      return
    }
    drawFrame(ev.data)
  }
}

async function drawFrame(buf) {
  // 单帧失败只丢帧，绝不能让 rejection 流到全局（async 函数无 try-catch 会静默堆栈报错）
  let bmp = null
  try {
    if (!buf || buf.byteLength < 20) return
    const dv = new DataView(buf)
    if (dv.getUint32(0, true) !== 0x444F4E56) return
    const w = dv.getUint16(8, true)
    const h = dv.getUint16(10, true)
    const len = dv.getUint32(16, true)
    if (!w || !h) return
    if (20 + len > buf.byteLength) return   // 长度字段异常，防止坏帧
    const blob = new Blob([buf.slice(20, 20 + len)], { type: 'image/jpeg' })
    bmp = await createImageBitmap(blob)
    const c = cv.value
    if (!c) return
    if (c.width !== w || c.height !== h) {
      c.width = w; c.height = h
      // 源尺寸变化后重新约束平移，避免图像被拖出可视区
      if (pan.value.x || pan.value.y) nextTick(() => { pan.value = clampPan(pan.value.x, pan.value.y) })
    }
    c.getContext('2d').drawImage(bmp, 0, 0)
    hasFrame.value = true
    if (matchOverlayActive.value) renderMatchOverlay()
    drawRoi()
    // 实时画面下低频刷新边缘图；全分辨率边缘图降低刷新频率，避免卡顿
    const bigEdge = edgeCv.value && edgeCv.value.width * edgeCv.value.height > 4000000
    if (edgeActive.value && Date.now() - lastEdgeAt > (bigEdge ? 1200 : 400)) renderEdges()
  } catch (e) {
    // 解码失败（半帧/坏帧）：静默丢帧
  } finally {
    // 提前 return 的所有路径都要释放位图，否则按帧频率泄漏原生内存
    if (bmp && bmp.close) bmp.close()
  }
}

/* ---------- 边缘预览（ROI 框选辅助） ---------- */
let lastEdgeAt = 0
let edgeZoomTimer = null

function renderEdges() {
  const c = cv.value, o = edgeCv.value
  if (!c || !o || !c.width || !c.height) return
  // 预览适配窗口时用 1400px 边缘图；放大后按倍率提高到源图分辨率，
  // 这样 1:1 及以上查看小目标时边缘不会糊成一团。视频流限制在 2000px。
  const fullSide = Math.max(c.width, c.height)
  let maxSide = Math.max(1400, Math.round(1400 * zoom.value))
  maxSide = Math.min(maxSide, fullSide, 4200)
  if (live.value) maxSide = Math.min(maxSide, 2000)
  const k = Math.min(1, maxSide / fullSide)
  const w = Math.max(2, Math.round(c.width * k))
  const h = Math.max(2, Math.round(c.height * k))
  let data
  try {
    const tmp = document.createElement('canvas')
    tmp.width = w; tmp.height = h
    const tg = tmp.getContext('2d', { willReadFrequently: true })
    tg.drawImage(c, 0, 0, w, h)
    data = tg.getImageData(0, 0, w, h).data
  } catch (e) { return }
  const gray = new Uint8ClampedArray(w * h)
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    gray[i] = data[j] * 0.299 + data[j + 1] * 0.587 + data[j + 2] * 0.114
  }
  const mag = new Uint16Array(w * h)
  let maxMag = 1
  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w
    for (let x = 1; x < w - 1; x++) {
      const gx = (gray[r0 + x + 1] + 2 * gray[r1 + x + 1] + gray[r2 + x + 1])
               - (gray[r0 + x - 1] + 2 * gray[r1 + x - 1] + gray[r2 + x - 1])
      const gy = (gray[r2 + x - 1] + 2 * gray[r2 + x] + gray[r2 + x + 1])
               - (gray[r0 + x - 1] + 2 * gray[r0 + x] + gray[r0 + x + 1])
      const m = Math.min(65535, Math.abs(gx) + Math.abs(gy))
      mag[r1 + x] = m
      if (m > maxMag) maxMag = m
    }
  }
  const thr = Math.max(45, Math.min(220, maxMag * 0.18))
  const out = new ImageData(w, h)
  const px = out.data
  for (let i = 0; i < mag.length; i++) {
    if (mag[i] < thr) continue
    const j = i * 4
    px[j] = 0; px[j + 1] = 229; px[j + 2] = 255; px[j + 3] = 235
  }
  o.width = w; o.height = h
  o.getContext('2d').putImageData(out, 0, 0)
  lastEdgeAt = Date.now()
}

function toggleEdges() {
  showEdges.value = !showEdges.value
  if (showEdges.value) nextTick(renderEdges)
}

watch(() => state.cropping && !!state.cropNodeId, v => {
  if (v) {
    showEdges.value = true
    nextTick(renderEdges)
  }
})
watch(edgeActive, v => { if (v) nextTick(renderEdges) })
watch(matchOverlayActive, () => nextTick(renderMatchOverlay))
watch(() => state.stats, () => { if (matchOverlayActive.value) nextTick(renderMatchOverlay) })
watch(zoom, () => {
  if (!edgeActive.value) return
  if (edgeZoomTimer) clearTimeout(edgeZoomTimer)
  edgeZoomTimer = setTimeout(renderEdges, 240)
})

/* ---------- 屏幕坐标叠层：持久 ROI 边框 + 框选矩形 ---------- */
let startScreen = null

// 叠层画在 stage 的屏幕坐标里，不参与 frame 的 scale 变换，
// 因此放大到 2400% 时线宽仍然是 1.5px，不会变成几十像素粗。
function syncScreenCanvas(o) {
  const st = stage.value
  if (!o || !st) return null
  const w = Math.max(1, st.clientWidth)
  const h = Math.max(1, st.clientHeight)
  const dpr = window.devicePixelRatio || 1
  const pw = Math.round(w * dpr)
  const ph = Math.round(h * dpr)
  if (o.width !== pw || o.height !== ph) {
    o.width = pw
    o.height = ph
  }
  const g = o.getContext('2d')
  if (!g) return null
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  g.clearRect(0, 0, w, h)
  return { g, w, h }
}

function stagePoint(e) {
  const r = stage.value.getBoundingClientRect()
  return { x: e.clientX - r.left, y: e.clientY - r.top }
}

/* ---------- 中间节点匹配结果叠加 ----------
 * 仅当预览的是 draw=false 的轮廓匹配节点时启用；直接根据 stats.items 在
 * 前端画旋转框和角度，不修改节点输出，因此不会污染下游位置修正/测量。 */
function renderMatchOverlay() {
  const o = matchCv.value
  const c = cv.value
  if (!o || !c || !c.width || !c.height) return
  const g = o.getContext('2d')
  if (!g) return
  if (o.width !== c.width || o.height !== c.height) {
    o.width = c.width
    o.height = c.height
  }
  g.clearRect(0, 0, o.width, o.height)
  if (!matchOverlayActive.value) return
  const p = (matchPreviewNode.value && matchPreviewNode.value.data.params) || {}
  drawMatchOverlay(g, matchPreviewItems.value, o.width, o.height, {
    showIndex: p.drawIndex !== false,
    showAngle: p.drawAngle !== false,
    lineWidth: p.lineWidth
  })
}

// 卡尺线叠加：宽度测量/间距检测用起止点百分比定义扫描线，
// 预览上直接画出卡尺带和检测到的边缘/边缘对，避免用户只能靠数字猜位置。
function drawCaliperOverlay(g, cr, sr, c) {
  const n = nodes.value.find(x => x.id === state.selectedId)
  if (!n || !CALIPER_OPS.has(n.data.op)) return
  const p = n.data.params || {}
  const X = v => cr.left - sr.left + Number(v ?? 0) * 0.01 * cr.width
  const Y = v => cr.top - sr.top + Number(v ?? 0) * 0.01 * cr.height
  const x1 = X(p.x1Pct), y1 = Y(p.y1Pct)
  const x2 = X(p.x2Pct), y2 = Y(p.y2Pct)
  const dx = x2 - x1, dy = y2 - y1
  const len = Math.hypot(dx, dy)
  if (len < 2) return
  const ux = dx / len, uy = dy / len
  const nx = -uy, ny = ux
  const scale = c.height ? cr.height / c.height : 1
  const half = Math.max(0.5, Number(p.caliperWidth || 5) * scale * 0.5)
  g.save()
  g.strokeStyle = '#ffb454'
  g.lineWidth = 1
  g.setLineDash([6, 3])
  g.beginPath()
  g.moveTo(x1 + nx * half, y1 + ny * half)
  g.lineTo(x2 + nx * half, y2 + ny * half)
  g.moveTo(x1 - nx * half, y1 - ny * half)
  g.lineTo(x2 - nx * half, y2 - ny * half)
  g.stroke()
  g.setLineDash([])
  g.beginPath()
  g.moveTo(x1, y1); g.lineTo(x2, y2)
  g.stroke()
  g.fillStyle = '#ffb454'
  g.fillRect(x1 - 3, y1 - 3, 6, 6)
  g.fillRect(x2 - 3, y2 - 3, 6, 6)

  const st = (state.stats && Array.isArray(state.stats.nodes))
    ? (state.stats.nodes.find(k => k.id === n.id) || {}).stats : null
  if (st) {
    const at = pos => ({ x: x1 + ux * Number(pos || 0), y: y1 + uy * Number(pos || 0) })
    if (Array.isArray(st.edges)) {
      g.strokeStyle = '#7dd3fc'
      for (const e of st.edges) {
        const q = at(e.pos)
        g.beginPath()
        g.moveTo(q.x - nx * 4, q.y - ny * 4)
        g.lineTo(q.x + nx * 4, q.y + ny * 4)
        g.stroke()
      }
    }
    if (Array.isArray(st.pairs)) {
      g.strokeStyle = '#21d07a'
      g.lineWidth = 1.5
      for (const pair of st.pairs) {
        const a = at(pair.pos1), b = at(pair.pos2)
        g.beginPath()
        g.moveTo(a.x - nx * 6, a.y - ny * 6)
        g.lineTo(a.x + nx * 6, a.y + ny * 6)
        g.moveTo(b.x - nx * 6, b.y - ny * 6)
        g.lineTo(b.x + nx * 6, b.y + ny * 6)
        g.moveTo(a.x, a.y); g.lineTo(b.x, b.y)
        g.stroke()
      }
    }
  }
  g.font = '11px Consolas, monospace'
  g.fillStyle = 'rgba(16,20,28,.86)'
  const label = n.data.op === 'spacing_measure' ? 'PITCH' : 'CALIPER'
  const tw = g.measureText(label).width
  g.fillRect(x1, Math.max(0, y1 - 20), tw + 10, 15)
  g.fillStyle = '#ffb454'
  g.fillText(label, x1 + 5, Math.max(11, y1 - 8))
  g.restore()
}

function drawRoi() {
  const s = syncScreenCanvas(roiCv.value)
  if (!s) return
  const c = cv.value
  if (!c || !hasFrame.value || state.cropping) return
  const cr = c.getBoundingClientRect()
  const sr = stage.value.getBoundingClientRect()
  const g = s.g
  g.save()
  drawCaliperOverlay(g, cr, sr, c)
  g.strokeStyle = '#ffb454'
  g.fillStyle = 'rgba(255,180,84,.07)'
  g.lineWidth = 1.5
  g.setLineDash([7, 4])
  let minX = Infinity, minY = Infinity

  const shapes = displayShapes.value
  if (shapes.length) {
    const S = Math.min(cr.width, cr.height)
    const X = nx => cr.left - sr.left + nx * cr.width
    const Y = ny => cr.top - sr.top + ny * cr.height
    for (let si = 0; si < shapes.length; ++si) {
      const sh = shapes[si]
      const selected = state.editingRoi && si === state.roiSelected
      const isMask = !!sh.exclude
      g.strokeStyle = selected ? '#4a9eff' : (isMask ? '#ff6464' : '#ffb454')
      g.fillStyle = selected ? 'rgba(74,158,255,.12)'
        : (isMask ? 'rgba(255,100,100,.10)' : 'rgba(255,180,84,.07)')
      g.lineWidth = selected ? 2 : 1.5
      g.setLineDash(selected ? [] : [7, 4])
      const handle = (x, y) => {
        g.fillStyle = '#4a9eff'
        g.fillRect(x - 3, y - 3, 6, 6)
      }
      if (sh.type === 'rect') {
        const x = X(sh.x), y = Y(sh.y), w = sh.w * cr.width, h = sh.h * cr.height
        if (w < 2 || h < 2) continue
        g.fillRect(x, y, w, h)
        g.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1))
        if (selected) {
          handle(x, y); handle(x + w, y); handle(x, y + h); handle(x + w, y + h)
        }
        minX = Math.min(minX, x); minY = Math.min(minY, y)
      } else if (sh.type === 'circle') {
        const cx = X(sh.cx), cy = Y(sh.cy), r = sh.r * S
        if (r < 2) continue
        g.beginPath()
        g.arc(cx, cy, r, 0, Math.PI * 2)
        g.fill(); g.stroke()
        if (selected) { handle(cx, cy); handle(cx + r, cy) }
        minX = Math.min(minX, cx - r); minY = Math.min(minY, cy - r)
      } else if (sh.type === 'polygon' && Array.isArray(sh.points) && sh.points.length >= 3) {
        g.beginPath()
        sh.points.forEach(([nx, ny], i) => {
          const x = X(nx), y = Y(ny)
          if (i === 0) g.moveTo(x, y); else g.lineTo(x, y)
          minX = Math.min(minX, x); minY = Math.min(minY, y)
        })
        g.closePath()
        g.fill(); g.stroke()
        if (selected) {
          g.fillStyle = 'rgba(74,158,255,.12)'
          for (const [nx, ny] of sh.points) handle(X(nx), Y(ny))
        }
      }
    }
    g.setLineDash([])
  } else {
    const roi = roiRect.value
    if (!roi) { g.restore(); return }
    const x = cr.left - sr.left + roi.x * 0.01 * cr.width
    const y = cr.top - sr.top + roi.y * 0.01 * cr.height
    const w = roi.w * 0.01 * cr.width
    const h = roi.h * 0.01 * cr.height
    if (w < 2 || h < 2) { g.restore(); return }
    g.fillRect(x, y, w, h)
    g.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1))
    minX = x; minY = y
  }

  g.setLineDash([])
  if (Number.isFinite(minX) && Number.isFinite(minY)) {
    g.font = '11px Consolas, monospace'
    const label = shapes.some(s => s.exclude) ? 'ROI / MASK' : 'ROI'
    const tw = g.measureText(label).width
    const ly = Math.max(12, minY - 6)
    g.fillStyle = 'rgba(16,20,28,.86)'
    g.fillRect(minX, ly - 11, tw + 10, 15)
    g.fillStyle = '#ffb454'
    g.fillText(label, minX + 5, ly)
  }
  g.restore()
}

function drawCropShape(a, b) {
  const s = syncScreenCanvas(cropCv.value)
  if (!s) return
  const g = s.g
  const mode = state.cropMode || 'template-rect'
  g.fillStyle = 'rgba(74,158,255,.12)'
  g.strokeStyle = '#4a9eff'
  g.lineWidth = 1.5
  g.setLineDash([4, 3])
  if (mode === 'roi-circle') {
    const r = Math.hypot(b.x - a.x, b.y - a.y)
    g.beginPath()
    g.arc(a.x, a.y, r, 0, Math.PI * 2)
    g.fill()
    g.stroke()
  } else {
    const x = Math.min(a.x, b.x)
    const y = Math.min(a.y, b.y)
    const w = Math.abs(b.x - a.x)
    const h = Math.abs(b.y - a.y)
    g.fillRect(x, y, w, h)
    g.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1))
  }
  g.setLineDash([])
}

function drawCropPolygon() {
  const s = syncScreenCanvas(cropCv.value)
  const c = cv.value
  if (!s || !c) return
  const cr = c.getBoundingClientRect()
  const sr = stage.value.getBoundingClientRect()
  const pts = roiPolyPoints.value.map(p => ({
    x: cr.left - sr.left + p.x / c.width * cr.width,
    y: cr.top - sr.top + p.y / c.height * cr.height
  }))
  const g = s.g
  if (!pts.length) return
  g.fillStyle = 'rgba(74,158,255,.12)'
  g.strokeStyle = '#4a9eff'
  g.lineWidth = 1.5
  g.setLineDash([4, 3])
  g.beginPath()
  g.moveTo(pts[0].x, pts[0].y)
  for (let i = 1; i < pts.length; i++) g.lineTo(pts[i].x, pts[i].y)
  if (pts.length >= 3) {
    g.closePath()
    g.fill()
  }
  g.stroke()
  g.setLineDash([])
  g.fillStyle = '#4a9eff'
  for (const p of pts) {
    g.beginPath()
    g.arc(p.x, p.y, 3, 0, Math.PI * 2)
    g.fill()
  }
}

function finishRoiPolygon() {
  if (!state.cropping || state.cropMode !== 'roi-polygon') return
  const clean = []
  for (const p of roiPolyPoints.value) {
    const last = clean[clean.length - 1]
    if (last && Math.hypot(p.x - last.x, p.y - last.y) < 1.5) continue
    clean.push(p)
  }
  roiPolyPoints.value = []
  clearCropOverlay()
  if (clean.length < 3) return
  emit('crop', { mode: 'roi-polygon', points: clean })
}

function clearCropOverlay() {
  const o = cropCv.value
  if (o) {
    const g = o.getContext('2d')
    if (g) g.clearRect(0, 0, o.width, o.height)
  }
  startScreen = null
}

watch(() => state.cropping, v => {
  if (!v) {
    roiPolyPoints.value = []
    clearCropOverlay()
  }
})
watch([roiRect, displayShapes, zoom, () => pan.value.x, () => pan.value.y, hasFrame,
       () => state.cropping, () => state.editingRoi, () => state.roiSelected,
       () => state.selectedId, () => state.stats], () => {
  nextTick(drawRoi)
  setTimeout(drawRoi, 150)   // 等 .pv-frame 的 120ms 缩放过渡结束
})

function localPoint(e) {
  const r = cv.value.getBoundingClientRect()
  // 画布外层套了 transform: scale(zoom)，屏幕坐标要除以倍率才回到布局坐标，
  // 否则放大后框选位置会整体偏移
  return { x: (e.clientX - r.left) / zoom.value, y: (e.clientY - r.top) / zoom.value, rect: r }
}

// 预览图上的实时像素坐标：getBoundingClientRect 已包含 zoom/pan 的变换，
// 直接用“屏幕坐标 × 原始尺寸 / 显示尺寸”换算，避免重复乘缩放倍率。
function imagePoint(e) {
  const c = cv.value
  if (!c || !hasFrame.value) return null
  const r = c.getBoundingClientRect()
  if (!r.width || !r.height) return null
  const x = (e.clientX - r.left) * (c.width / r.width)
  const y = (e.clientY - r.top) * (c.height / r.height)
  if (x < 0 || y < 0 || x >= c.width || y >= c.height) return null
  return { x: Math.round(x), y: Math.round(y) }
}

function onOverlayMove(e) {
  if (state.editingRoi) {
    onMove(e)
    cursor.value = imagePoint(e)
    return
  }
  if (state.cropping) onMove(e)
  cursor.value = imagePoint(e)
}

function onOverlayLeave(e) {
  if (state.editingRoi) {
    if (roiDrag.value) onUp(e)
  } else if (dragging.value && start) {
    onUp(e)
  }
  cursor.value = null
}

function onDown(e) {
  if (state.editingRoi && hasFrame.value) {
    const p = imagePoint(e)
    if (!p) return
    const c = cv.value
    // 已选中的多边形：优先检查是否拖顶点
    if (state.roiSelected >= 0 && state.roiSelected < roiEditShapes.value.length) {
      const sh = roiEditShapes.value[state.roiSelected]
      if (sh.type === 'polygon' && Array.isArray(sh.points)) {
        const tol = 10 * (c.width / Math.max(1, c.clientWidth))
        for (let vi = 0; vi < sh.points.length; ++vi) {
          const vx = Number(sh.points[vi][0]) * c.width
          const vy = Number(sh.points[vi][1]) * c.height
          if (Math.hypot(p.x - vx, p.y - vy) <= tol) {
            roiDrag.value = { mode: 'vertex', idx: state.roiSelected, vi, start: p,
                              origin: JSON.parse(JSON.stringify(sh)) }
            return
          }
        }
      }
    }
    for (let i = roiEditShapes.value.length - 1; i >= 0; --i) {
      if (shapeHitTest(roiEditShapes.value[i], p.x, p.y, c)) {
        state.roiSelected = i
        roiDrag.value = { mode: 'move', idx: i, start: p,
                          origin: JSON.parse(JSON.stringify(roiEditShapes.value[i])) }
        nextTick(drawRoi)
        return
      }
    }
    state.roiSelected = -1
    nextTick(drawRoi)
    return
  }
  if (!state.cropping || !hasFrame.value) return
  if (state.cropMode === 'roi-polygon') {
    const p = localPoint(e)
    if (!p) return
    const c = cv.value
    // 布局坐标 → 图像像素坐标，后续按原图宽高归一化
    const ip = {
      x: Math.max(0, Math.min(c.width - 1, p.x * (c.width / c.clientWidth))),
      y: Math.max(0, Math.min(c.height - 1, p.y * (c.height / c.clientHeight)))
    }
    const last = roiPolyPoints.value[roiPolyPoints.value.length - 1]
    if (!last || Math.hypot(ip.x - last.x, ip.y - last.y) > 1.5)
      roiPolyPoints.value.push(ip)
    drawCropPolygon()
    return
  }
  clearCropOverlay()
  const p = localPoint(e)
  start = p
  startScreen = stagePoint(e)
  dragging.value = true
}

function onMove(e) {
  if (state.editingRoi && roiDrag.value) {
    const p = imagePoint(e)
    if (!p) return
    const c = cv.value
    const W = c.width, H = c.height
    const d = roiDrag.value
    const sh = roiEditShapes.value[d.idx]
    if (!sh) return
    if (d.mode === 'vertex' && sh.type === 'polygon' &&
        Array.isArray(sh.points) && d.vi < sh.points.length) {
      sh.points[d.vi] = [clamp01(p.x / W), clamp01(p.y / H)]
    } else {
      const dx = (p.x - d.start.x) / W
      const dy = (p.y - d.start.y) / H
      const o = d.origin
      if (sh.type === 'rect') {
        const w = Number(o.w || 0), h = Number(o.h || 0)
        sh.x = Math.max(0, Math.min(1 - w, Number(o.x || 0) + dx))
        sh.y = Math.max(0, Math.min(1 - h, Number(o.y || 0) + dy))
      } else if (sh.type === 'circle') {
        sh.cx = clamp01(Number(o.cx || 0) + dx)
        sh.cy = clamp01(Number(o.cy || 0) + dy)
      } else if (sh.type === 'polygon' && Array.isArray(o.points)) {
        sh.points = o.points.map(([x, y]) => [clamp01(Number(x) + dx), clamp01(Number(y) + dy)])
      }
    }
    nextTick(drawRoi)
    return
  }
  if (!dragging.value || !start || !startScreen) return
  drawCropShape(startScreen, stagePoint(e))
}

function onUp(e) {
  if (state.editingRoi) {
    if (roiDrag.value) {
      roiDrag.value = null
      commitRoiEdit()
      nextTick(drawRoi)
    }
    return
  }
  if (state.cropMode === 'roi-polygon') return
  if (!dragging.value || !start) return
  dragging.value = false
  const p = localPoint(e)
  const c = cv.value
  if (!p) {
    start = null
    clearCropOverlay()
    return
  }
  const sx = c.width / c.clientWidth
  const sy = c.height / c.clientHeight
  let x = Math.min(start.x, p.x)
  let y = Math.min(start.y, p.y)
  let w = Math.abs(p.x - start.x)
  let h = Math.abs(p.y - start.y)
  const from = start
  start = null
  clearCropOverlay()
  if (state.cropMode === 'roi-circle') {
    const r = Math.hypot(p.x - from.x, p.y - from.y)
    if (r < 4) return
    emit('crop', { mode: 'roi-circle', cx: from.x * sx, cy: from.y * sy, r: r * sx })
    return
  }
  if (w * zoom.value < 6 || h * zoom.value < 6) return
  x = Math.round(x * sx)
  y = Math.round(y * sy)
  w = Math.round(w * sx)
  h = Math.round(h * sy)
  x = Math.max(0, Math.min(x, c.width - 2))
  y = Math.max(0, Math.max(0, Math.min(y, c.height - 2)))
  w = Math.min(w, c.width - x)
  h = Math.min(h, c.height - y)
  if (w < 4 || h < 4) return
  emit('crop', {
    mode: state.cropNodeId ? (state.cropMode || 'roi-rect') : 'template-rect',
    x, y, w, h
  })
}

function onKey(e) {
  if (state.editingRoi) {
    if (e.key === 'Escape') {
      state.editingRoi = false
      state.roiSelected = -1
      roiDrag.value = null
      return
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && state.roiSelected >= 0) {
      e.preventDefault()
      e.stopImmediatePropagation()
      roiEditShapes.value.splice(state.roiSelected, 1)
      state.roiSelected = -1
      commitRoiEdit()
      if (!roiEditShapes.value.length) state.editingRoi = false
      nextTick(drawRoi)
      return
    }
  }
  if (e.key === 'Escape' && state.cropping) {
    state.cropping = false
    dragging.value = false
    start = null
    roiPolyPoints.value = []
    clearCropOverlay()
  } else if (e.key === 'Enter' && state.cropping && state.cropMode === 'roi-polygon') {
    finishRoiPolygon()
  }
}

let stageResize = null
onMounted(() => {
  connect()
  window.addEventListener('keydown', onKey)
  if (stage.value && typeof ResizeObserver !== 'undefined') {
    stageResize = new ResizeObserver(() => drawRoi())
    stageResize.observe(stage.value)
  }
})
onBeforeUnmount(() => {
  disposed = true
  window.removeEventListener('keydown', onKey)
  window.removeEventListener('mousemove', onStageMove)
  window.removeEventListener('mouseup', onStageUp)
  if (retry) clearTimeout(retry)
  if (edgeZoomTimer) clearTimeout(edgeZoomTimer)
  if (stageResize) stageResize.disconnect()
  if (ws) { try { ws.close() } catch (e) {} }
})
</script>

<template>
  <div class="preview">
    <div class="pv-hd">
      <span>结果预览</span>
      <span class="badge" :class="{ live }">{{ live ? '实时' : '单帧' }}</span>
      <span class="mini" />
      <slot name="tools" />
      <el-tooltip content="重新处理当前图像并推送预览" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="Refresh" :loading="refreshing" @click="refresh" />
      </el-tooltip>
      <el-tooltip content="缩小" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="ZoomOut" :disabled="zoom <= ZOOM_MIN" @click="zoomBy(-zoomStepFor(zoom))" />
      </el-tooltip>
      <span class="pv-zoom-val">{{ Math.round(zoom * 100) }}%</span>
      <el-tooltip content="放大（滚轮以光标为中心；按住左键拖动画面平移）" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="ZoomIn" :disabled="zoom >= ZOOM_MAX" @click="zoomBy(zoomStepFor(zoom))" />
      </el-tooltip>
      <el-tooltip content="适应窗口（重置缩放与位置）" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="FullScreen" @click="zoomFit" />
      </el-tooltip>
      <el-tooltip content="原始像素 1:1（之后仍可继续放大）" placement="bottom" :show-after="300">
        <el-button class="pv-tool pv-tool-text" size="small" text @click="zoomNative">1:1</el-button>
      </el-tooltip>
      <el-tooltip content="显示/隐藏图像边缘（框选 ROI 时自动开启）" placement="bottom" :show-after="300">
        <el-button class="pv-tool" :class="{ active: showEdges }" size="small" text :icon="View" @click="toggleEdges" />
      </el-tooltip>
    </div>
    <div class="pv-viewbar">
      <span class="pv-viewlab">查看输出</span>
      <el-select
        :model-value="previewNodeId"
        size="small"
        class="pv-viewsel"
        placeholder="最终结果"
        @change="onViewNodeChange"
      >
        <el-option label="最终结果（管线终点）" value="" />
        <el-option v-for="n in viewNodes" :key="n.id" :value="n.id" :label="n.label" />
      </el-select>
      <span v-if="matchOverlayActive" class="pv-viewhint on">已叠加匹配结果</span>
      <span v-else-if="previewNodeId" class="pv-viewhint">中间节点 · 不影响终点</span>
    </div>
    <div
      ref="stage"
      class="pv-stage"
      :class="{ 'can-pan': hasFrame && !state.cropping, panning }"
      @wheel="onWheel"
      @mousedown="onStageDown"
      @mouseleave="cursor = null"
    >
      <div
        v-show="hasFrame"
        class="pv-frame"
        :class="{ 'no-anim': panning }"
        :style="{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }"
      >
        <canvas ref="cv" class="pv-img" :class="{ pixelated: zoom >= 4 }"></canvas>
        <canvas ref="matchCv" class="pv-match" v-show="matchOverlayActive"></canvas>
        <canvas ref="edgeCv" class="pv-edge" :class="{ pixelated: zoom >= 4 }" v-show="edgeActive"></canvas>
        <canvas
          ref="ov"
          class="pv-ov"
          :class="{ cropping: state.cropping, editing: state.editingRoi }"
          @mousedown="onDown"
          @mousemove="onOverlayMove"
          @mouseup="onUp"
          @mouseleave="onOverlayLeave"
          @dblclick.prevent="finishRoiPolygon"
          @contextmenu.prevent="finishRoiPolygon"
        ></canvas>
      </div>
      <canvas ref="roiCv" class="pv-screen-ov pv-roi-ov"></canvas>
      <canvas ref="cropCv" class="pv-screen-ov pv-crop-ov"></canvas>
      <div v-if="!hasFrame" class="pv-hint">在画布上添加数据源节点并选择文件后，处理结果显示在这里</div>
      <div v-if="state.cropping && !dragging" class="pv-guide">
        <div class="pv-guide-box">
          <el-icon><Crop /></el-icon>
          <span v-if="hasFrame && state.cropMode === 'roi-polygon'">依次点击顶点绘制多边形搜索区</span>
          <span v-else-if="hasFrame">在图像上按住左键拖拽框选{{ state.cropNodeId ? (state.cropMode === 'roi-circle' ? '圆形搜索区' : (state.cropMode === 'mask-rect' ? '屏蔽区' : '搜索区域')) : '' }}</span>
          <span v-else>等待数据源图像…</span>
          <small v-if="state.cropMode === 'roi-polygon'">双击 / 右键 / Enter 闭合 · 按 Esc 取消</small>
          <small v-else-if="state.cropNodeId">青色为图像边缘 · 松开后应用搜索区 · 按 Esc 取消</small>
          <small v-else>松开后命名 · 按 Esc 取消</small>
        </div>
      </div>
      <div v-if="statsLine" class="pv-stat">{{ statsLine }}</div>
      <div v-if="cursor" class="pv-coord">X {{ cursor.x }} · Y {{ cursor.y }}</div>
    </div>
    <div v-if="hitItems.length" class="pv-hits">
      <span
        v-for="h in hitItems"
        :key="h.id"
        class="pv-hit"
        :class="{ miss: !h.hit, err: !!h.error }"
      >
        <el-icon><component :is="h.hit ? CircleCheck : CircleClose" /></el-icon>
        <b>{{ h.name }}</b>
        <span>{{ h.error || (h.hit ? '命中' : '未命中') }}</span>
        <em v-if="h.detail">{{ h.detail }}</em>
      </span>
    </div>
  </div>
</template>
