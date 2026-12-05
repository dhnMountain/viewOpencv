<script setup>
import { onMounted, onBeforeUnmount, ref, computed, nextTick } from 'vue'
import { Crop, Refresh, ZoomIn, ZoomOut, FullScreen, CircleCheck, CircleClose } from '@element-plus/icons-vue'
import { state } from '../store'
import { api } from '../api'
import { ElMessage } from 'element-plus'

const emit = defineEmits(['crop'])

const stage = ref(null)
const cv = ref(null)
const ov = ref(null)
const hasFrame = ref(false)
const dragging = ref(false)
const zoom = ref(1)          // 预览缩放倍率（仅显示，不改变画布原始像素）
const pan = ref({ x: 0, y: 0 })   // 平移偏移（屏幕像素，缩放后）
const panning = ref(false)
const refreshing = ref(false)

const ZOOM_MIN = 0.5
const ZOOM_MAX = 6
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
    if (s.best !== undefined) detail = `最高 ${Number(s.best).toFixed(2)}`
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

function setZoom(v) {
  zoom.value = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(v * 100) / 100))
  pan.value = clampPan(pan.value.x, pan.value.y)
}
function zoomBy(delta) { setZoom(zoom.value + delta) }
function zoomFit() { zoom.value = 1; pan.value = { x: 0, y: 0 } }

function onWheel(e) {
  if (!hasFrame.value) return
  e.preventDefault()
  zoomBy(e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP)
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
  } catch (e) {
    // 解码失败（半帧/坏帧）：静默丢帧
  } finally {
    // 提前 return 的所有路径都要释放位图，否则按帧频率泄漏原生内存
    if (bmp && bmp.close) bmp.close()
  }
}

/* ---------- 框选 ---------- */
function syncOverlay() {
  const c = cv.value, o = ov.value
  if (!c || !o) return
  const w = Math.round(c.clientWidth)
  const h = Math.round(c.clientHeight)
  if (o.width !== w || o.height !== h) { o.width = w; o.height = h }
}

function ctx2d() { return ov.value ? ov.value.getContext('2d') : null }

function clearOverlay() {
  const g = ctx2d()
  if (g && ov.value) g.clearRect(0, 0, ov.value.width, ov.value.height)
}

function localPoint(e) {
  const r = cv.value.getBoundingClientRect()
  // 画布外层套了 transform: scale(zoom)，屏幕坐标要除以倍率才回到布局坐标，
  // 否则放大后框选位置会整体偏移
  return { x: (e.clientX - r.left) / zoom.value, y: (e.clientY - r.top) / zoom.value, rect: r }
}

function onDown(e) {
  if (!state.cropping || !hasFrame.value) return
  syncOverlay()
  clearOverlay()
  const p = localPoint(e)
  start = p
  dragging.value = true
}

function onMove(e) {
  if (!dragging.value || !start) return
  const p = localPoint(e)
  const g = ctx2d()
  if (!g) return
  g.clearRect(0, 0, ov.value.width, ov.value.height)
  g.strokeStyle = '#4a9eff'
  g.lineWidth = 1.5
  g.setLineDash([4, 3])
  g.strokeRect(start.x, start.y, p.x - start.x, p.y - start.y)
  g.setLineDash([])
  g.fillStyle = 'rgba(74,158,255,.12)'
  g.fillRect(start.x, start.y, p.x - start.x, p.y - start.y)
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
  clearOverlay()
  if (w < 6 || h < 6) return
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
    clearOverlay()
  }
}

onMounted(() => {
  connect()
  window.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  disposed = true
  window.removeEventListener('keydown', onKey)
  window.removeEventListener('mousemove', onStageMove)
  window.removeEventListener('mouseup', onStageUp)
  if (retry) clearTimeout(retry)
  if (ws) { try { ws.close() } catch (e) {} }
})
</script>

<template>
  <div class="preview">
    <div class="pv-hd">
      <span>结果预览</span>
      <span class="badge">最终输出</span>
      <span class="mini" />
      <slot name="tools" />
      <el-tooltip content="重新处理当前图像并推送预览" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="Refresh" :loading="refreshing" @click="refresh" />
      </el-tooltip>
      <el-tooltip content="缩小" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="ZoomOut" :disabled="zoom <= ZOOM_MIN" @click="zoomBy(-ZOOM_STEP)" />
      </el-tooltip>
      <span class="pv-zoom-val">{{ Math.round(zoom * 100) }}%</span>
      <el-tooltip content="放大（滚轮缩放；按住左键拖动画面平移）" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="ZoomIn" :disabled="zoom >= ZOOM_MAX" @click="zoomBy(ZOOM_STEP)" />
      </el-tooltip>
      <el-tooltip content="适应窗口（重置缩放与位置）" placement="bottom" :show-after="300">
        <el-button class="pv-tool" size="small" text :icon="FullScreen" @click="zoomFit" />
      </el-tooltip>
    </div>
    <div
      ref="stage"
      class="pv-stage"
      :class="{ 'can-pan': hasFrame && !state.cropping, panning }"
      @wheel="onWheel"
      @mousedown="onStageDown"
    >
      <div
        v-show="hasFrame"
        class="pv-frame"
        :class="{ 'no-anim': panning }"
        :style="{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }"
      >
        <canvas ref="cv" class="pv-img"></canvas>
        <canvas
          ref="ov"
          class="pv-ov"
          :class="{ cropping: state.cropping }"
          @mousedown="onDown"
          @mousemove="onMove"
          @mouseup="onUp"
          @mouseleave="onUp"
        ></canvas>
      </div>
      <div v-if="!hasFrame" class="pv-hint">在画布上添加数据源节点并选择文件后，处理结果显示在这里</div>
      <div v-if="state.cropping && !dragging" class="pv-guide">
        <div class="pv-guide-box">
          <el-icon><Crop /></el-icon>
          <span v-if="hasFrame">在图像上按住左键拖拽框选</span>
          <span v-else>等待数据源图像…</span>
          <small>松开后命名 · 按 Esc 取消</small>
        </div>
      </div>
      <div v-if="statsLine" class="pv-stat">{{ statsLine }}</div>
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
