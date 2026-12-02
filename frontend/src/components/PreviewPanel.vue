<script setup>
import { onMounted, onBeforeUnmount, ref, computed } from 'vue'
import { Crop } from '@element-plus/icons-vue'
import { state } from '../store'

const emit = defineEmits(['crop'])

const cv = ref(null)
const ov = ref(null)
const hasFrame = ref(false)
const dragging = ref(false)

let ws = null
let retry = null
let start = null
let disposed = false   // 卸载后 ws.close() 仍会异步触发 onclose，防止僵尸重连

const statsLine = computed(() => {
  const s = state.stats
  if (!s || !s.width) return ''
  return `帧 ${s.frameId} · ${s.width}×${s.height} · ${(s.totalMs || 0).toFixed(1)}ms`
})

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
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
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
  return { x: e.clientX - r.left, y: e.clientY - r.top, rect: r }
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
      <span style="font-size:11px;color:#5b6474">{{ state.cropping ? '拖拽框选模板区域' : '' }}</span>
    </div>
    <div class="pv-stage">
      <div v-show="hasFrame" style="position:relative;display:inline-block;max-width:100%;max-height:100%">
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
  </div>
</template>
