<script setup>
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { nodes, state, closeNodeWindow } from '../store'
import { drawMatchOverlay } from '../matchOverlay'

const props = defineProps({
  nodeId: { type: String, required: true },
  index: { type: Number, default: 0 }
})

const CONTOUR_OPS = new Set(['contour_match', 'fast_match', 'high_precision_match'])
const cvEl = ref(null)
const hasImage = ref(false)
const dims = ref('')
const pos = ref({ x: 0, y: 0 })

const nodeInfo = computed(() => nodes.value.find(n => n.id === props.nodeId))
const title = computed(() => {
  const n = nodeInfo.value
  if (!n || !n.data) return props.nodeId
  const op = (state.operators || []).find(o => o.op === n.data.op)
  return `${props.nodeId} · ${(op && op.title) || n.data.op}`
})
const matchItems = computed(() => {
  const n = nodeInfo.value
  if (!n || n.type === 'source' || !n.data) return []
  if (!CONTOUR_OPS.has(n.data.op)) return []
  // draw=true 时后端已经把框画进图里，避免重复叠加
  if (!n.data.params || n.data.params.draw !== false) return []
  const arr = (state.stats && state.stats.nodes) || []
  const st = arr.find(x => x.id === props.nodeId)
  return st && st.stats && Array.isArray(st.stats.items) ? st.stats.items : []
})

let pollTimer = null
let disposed = false
let drag = null

function startPolling() {
  pollTimer = setTimeout(tick, 60)
}
async function tick() {
  pollTimer = null
  if (disposed) return
  try {
    const res = await fetch(`/api/preview/frame?id=${encodeURIComponent(props.nodeId)}&_=${Date.now()}`,
                            { cache: 'no-store' })
    if (res.ok) {
      const blob = await res.blob()
      const bmp = await createImageBitmap(blob)
      const c = cvEl.value
      if (c) {
        if (c.width !== bmp.width || c.height !== bmp.height) {
          c.width = bmp.width
          c.height = bmp.height
        }
        const g = c.getContext('2d')
        g.drawImage(bmp, 0, 0)
        const items = matchItems.value
        if (items.length) {
          const p = (nodeInfo.value && nodeInfo.value.data.params) || {}
          drawMatchOverlay(g, items, c.width, c.height, {
            showIndex: p.drawIndex !== false,
            showAngle: p.drawAngle !== false,
            lineWidth: p.lineWidth
          })
        }
        hasImage.value = true
        dims.value = `${bmp.width}×${bmp.height}`
      }
      if (bmp.close) bmp.close()
    }
  } catch (e) { /* 管线尚未输出该节点时保持上一帧 */ }
  if (!disposed) pollTimer = setTimeout(tick, 200)
}

function clampPos(x, y) {
  const w = window.innerWidth
  const h = window.innerHeight
  return {
    x: Math.min(Math.max(8, x), Math.max(8, w - 388)),
    y: Math.min(Math.max(56, y), Math.max(56, h - 330))
  }
}
function placeInitially() {
  // 右侧栏展开宽度 = 图标条 54 + 面板 424；窗口放在面板左侧，靠近软件右边缘，
  // 并且从“结果预览固定按钮”下方开始，不进入结果预览/参数面板内部。
  const expandedRail = 478
  const baseX = Math.max(12, window.innerWidth - expandedRail - 380 - 14)
  const col = Math.floor(props.index / 2)
  const row = props.index % 2
  pos.value = clampPos(baseX - col * 30, 110 + row * 320)
}
function onHeaderDown(e) {
  if (e.button !== 0) return
  drag = { sx: e.clientX, sy: e.clientY, ox: pos.value.x, oy: pos.value.y }
  window.addEventListener('mousemove', onDragMove)
  window.addEventListener('mouseup', onDragUp, { once: true })
  e.preventDefault()
}
function onDragMove(e) {
  if (!drag) return
  pos.value = clampPos(drag.ox + e.clientX - drag.sx, drag.oy + e.clientY - drag.sy)
}
function onDragUp() {
  drag = null
  window.removeEventListener('mousemove', onDragMove)
}
function close() {
  closeNodeWindow(props.nodeId)
}

onMounted(() => {
  placeInitially()
  startPolling()
})
onBeforeUnmount(() => {
  disposed = true
  clearTimeout(pollTimer)
  window.removeEventListener('mousemove', onDragMove)
})
</script>

<template>
  <div class="nfw" :style="{ left: pos.x + 'px', top: pos.y + 'px' }">
    <div class="nfw-hd" @mousedown="onHeaderDown">
      <i class="nfw-dot"></i>
      <span class="nfw-title">{{ title }}</span>
      <span class="nfw-dims">{{ dims }}</span>
      <button class="nfw-close" title="关闭" @mousedown.stop @click.stop="close">✕</button>
    </div>
    <div class="nfw-body">
      <canvas ref="cvEl" v-show="hasImage"></canvas>
      <div v-if="!hasImage" class="nfw-wait">等待处理器输出…</div>
    </div>
  </div>
</template>
