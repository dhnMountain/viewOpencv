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
// 放大后仍能看出搜索范围。任意形状 roiMask 不画矩形。
const CONTOUR_OPS = new Set(['contour_match', 'fast_match', 'high_precision_match'])
const roiRect = computed(() => {
  const n = nodes.value.find(x => x.id === state.selectedId)
  if (!n || n.type === 'source' || !n.data) return null
  if (!CONTOUR_OPS.has(n.data.op)) return null
  // 预览的是中间节点且尺寸/坐标系和源图不同（如位置修正的摆正图）时，
  // 源图百分比 ROI 不再适用，隐藏边框避免误读
  const st = state.stats
  if (st && st.width && st.height && st.srcWidth && st.srcHeight &&
      (st.width !== st.srcWidth || st.height !== st.srcHeight)) return null
  const p = n.data.params || {}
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
      const cov = s.items && s.items[0] && s.items[0].coverage
      if (cov !== undefined) detail += ` · 覆盖 ${Math.round(cov * 100)}%`
    }
    else if (s.inliers !== undefined) detail = `内点 ${s.inliers}/${s.matched ?? 0}`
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
  if (state.cropping || !hasFrame.value || e.button !== 0) return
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

function drawRoi() {
  const s = syncScreenCanvas(roiCv.value)
  if (!s) return
  const roi = roiRect.value
  const c = cv.value
  if (!roi || !c || !hasFrame.value || state.cropping) return
  const cr = c.getBoundingClientRect()
  const sr = stage.value.getBoundingClientRect()
  const x = cr.left - sr.left + roi.x * 0.01 * cr.width
  const y = cr.top - sr.top + roi.y * 0.01 * cr.height
  const w = roi.w * 0.01 * cr.width
  const h = roi.h * 0.01 * cr.height
  if (w < 2 || h < 2) return
  const g = s.g
  g.save()
  g.fillStyle = 'rgba(255,180,84,.07)'
  g.fillRect(x, y, w, h)
  g.strokeStyle = '#ffb454'
  g.lineWidth = 1.5
  g.setLineDash([7, 4])
  g.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1))
  g.setLineDash([])
  g.font = '11px Consolas, monospace'
  const label = 'ROI'
  const tw = g.measureText(label).width
  const ly = Math.max(12, y - 6)
  g.fillStyle = 'rgba(16,20,28,.86)'
  g.fillRect(x, ly - 11, tw + 10, 15)
  g.fillStyle = '#ffb454'
  g.fillText(label, x + 5, ly)
  g.restore()
}

function drawCropRect(a, b) {
  const s = syncScreenCanvas(cropCv.value)
  if (!s) return
  const g = s.g
  const x = Math.min(a.x, b.x)
  const y = Math.min(a.y, b.y)
  const w = Math.abs(b.x - a.x)
  const h = Math.abs(b.y - a.y)
  g.fillStyle = 'rgba(74,158,255,.12)'
  g.fillRect(x, y, w, h)
  g.strokeStyle = '#4a9eff'
  g.lineWidth = 1.5
  g.setLineDash([4, 3])
  g.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1))
  g.setLineDash([])
}

function clearCropOverlay() {
  const o = cropCv.value
  if (o) {
    const g = o.getContext('2d')
    if (g) g.clearRect(0, 0, o.width, o.height)
  }
  startScreen = null
}

watch([roiRect, zoom, () => pan.value.x, () => pan.value.y, hasFrame,
       () => state.cropping], () => {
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
  if (state.cropping) onMove(e)
  cursor.value = imagePoint(e)
}

function onOverlayLeave(e) {
  if (dragging.value && start) onUp(e)
  cursor.value = null
}

function onDown(e) {
  if (!state.cropping || !hasFrame.value) return
  clearCropOverlay()
  const p = localPoint(e)
  start = p
  startScreen = stagePoint(e)
  dragging.value = true
}

function onMove(e) {
  if (!dragging.value || !start || !startScreen) return
  drawCropRect(startScreen, stagePoint(e))
}

function onUp(e) {
  if (!dragging.value || !start) return
  dragging.value = false
  const p = localPoint(e)
  const c = cv.value
  const sx = c.width / c.clientWidth
  const sy = c.height / c.clientHeight
  let x = Math.min(start.x, p.x)
  let y = Math.min(start.y, p.y)
  let w = Math.abs(p.x - start.x)
  let h = Math.abs(p.y - start.y)
  start = null
  clearCropOverlay()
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
  emit('crop', { x, y, w, h })
}

function onKey(e) {
  if (e.key === 'Escape' && state.cropping) {
    state.cropping = false
    dragging.value = false
    start = null
    clearCropOverlay()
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
          :class="{ cropping: state.cropping }"
          @mousedown="onDown"
          @mousemove="onOverlayMove"
          @mouseup="onUp"
          @mouseleave="onOverlayLeave"
        ></canvas>
      </div>
      <canvas ref="roiCv" class="pv-screen-ov pv-roi-ov"></canvas>
      <canvas ref="cropCv" class="pv-screen-ov pv-crop-ov"></canvas>
      <div v-if="!hasFrame" class="pv-hint">在画布上添加数据源节点并选择文件后，处理结果显示在这里</div>
      <div v-if="state.cropping && !dragging" class="pv-guide">
        <div class="pv-guide-box">
          <el-icon><Crop /></el-icon>
          <span v-if="hasFrame">在图像上按住左键拖拽框选{{ state.cropNodeId ? '搜索区域' : '' }}</span>
          <span v-else>等待数据源图像…</span>
          <small v-if="state.cropNodeId">青色为图像边缘 · 松开后应用搜索 ROI · 按 Esc 取消</small>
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
