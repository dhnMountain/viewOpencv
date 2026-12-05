<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { api } from '../api'
import { state } from '../store'

const props = defineProps({
  modelValue: { type: Boolean, default: false },
  node: { type: Object, default: null }
})
const emit = defineEmits(['update:modelValue', 'saved'])

const visible = computed({
  get: () => props.modelValue,
  set: (v) => emit('update:modelValue', v)
})

const canvas = ref(null)
const img = ref(null)
const selectedAsset = ref('')
const assetOptions = computed(() => state.templates || [])

const params = ref({
  thresholdMode: 'manual', contrast: 30, chainMode: 'min', minChain: 0,
  polarity: 'ignore', speed: 4, feature: 1, modelX: 50, modelY: 50
})
const maskRects = ref([])
const maskPolygons = ref([])   // [{ points: [{x,y}, ...] }]
const polygonPoints = ref([])  // 正在绘制的多边形
const brushStrokes = ref([])   // { erase, width, points: [{x,y}] }
const brushSize = ref(12)
const modelName = ref('')
const previewPoints = ref([])
const trainStats = ref(null)
const tool = ref('point')
const drag = ref(null)
const previewing = ref(false)
const saving = ref(false)

const maskCount = computed(() =>
  maskRects.value.length + maskPolygons.value.length + brushStrokes.value.length
)

watch(() => props.modelValue, (v) => { if (v) init() })
watch(selectedAsset, () => {
  previewPoints.value = []
  trainStats.value = null
  if (props.modelValue) loadImage()
})
watch(params, () => redraw(), { deep: true })
watch(maskRects, () => redraw(), { deep: true })
watch(maskPolygons, () => redraw(), { deep: true })
watch(polygonPoints, () => redraw(), { deep: true })
watch(brushStrokes, () => redraw(), { deep: true })

function init() {
  if (!props.node) return
  const p = props.node.data.params || {}
  params.value = {
    thresholdMode: p.thresholdMode || 'manual',
    contrast: Number(p.contrast ?? 30),
    chainMode: p.chainMode || 'min',
    minChain: Number(p.minChain ?? 0),
    polarity: p.polarity || 'ignore',
    speed: Number(p.speed ?? 4),
    feature: Number(p.feature ?? 1),
    modelX: Number(p.modelX ?? 50),
    modelY: Number(p.modelY ?? 50)
  }
  maskRects.value = []
  maskPolygons.value = []
  polygonPoints.value = []
  brushStrokes.value = []
  previewPoints.value = []
  trainStats.value = null
  tool.value = 'point'
  selectedAsset.value = (props.node.data.params && props.node.data.params.asset) ||
    (state.templates[0] && state.templates[0].id) || ''
  const tpl = (state.templates || []).find(t => t.id === selectedAsset.value)
  modelName.value = `${tpl ? tpl.name : '轮廓'} 模型`
  loadImage()
}

function loadImage() {
  if (!selectedAsset.value) {
    img.value = null
    return
  }
  const im = new Image()
  im.onload = () => {
    img.value = im
    nextTick(redraw)
  }
  im.onerror = () => {
    img.value = null
    ElMessage.error('模板图像加载失败')
  }
  im.src = `/api/templates/${selectedAsset.value}/image?v=${Date.now()}`
}

function redraw() {
  const c = canvas.value
  const im = img.value
  if (!c || !im) return
  if (c.width !== im.naturalWidth || c.height !== im.naturalHeight) {
    c.width = im.naturalWidth
    c.height = im.naturalHeight
  }
  const g = c.getContext('2d')
  g.clearRect(0, 0, c.width, c.height)
  g.drawImage(im, 0, 0)

  // 排除区域
  for (const r of maskRects.value) {
    g.fillStyle = 'rgba(245, 108, 108, .28)'
    g.strokeStyle = 'rgba(245, 108, 108, .9)'
    g.lineWidth = Math.max(1, c.width / 300)
    g.fillRect(r.x, r.y, r.w, r.h)
    g.strokeRect(r.x, r.y, r.w, r.h)
  }
  if (drag.value && drag.value.rect) {
    const r = drag.value.rect
    g.setLineDash([4, 3])
    g.strokeStyle = '#f56c6c'
    g.lineWidth = 2
    g.strokeRect(r.x, r.y, r.w, r.h)
    g.setLineDash([])
  }

  // 多边形排除区域
  for (const poly of maskPolygons.value) {
    if (!poly.points || poly.points.length < 3) continue
    g.beginPath()
    g.moveTo(poly.points[0].x, poly.points[0].y)
    for (let i = 1; i < poly.points.length; i++) g.lineTo(poly.points[i].x, poly.points[i].y)
    g.closePath()
    g.fillStyle = 'rgba(245, 108, 108, .28)'
    g.fill()
    g.strokeStyle = 'rgba(245, 108, 108, .9)'
    g.lineWidth = Math.max(1, c.width / 300)
    g.stroke()
  }
  if (polygonPoints.value.length) {
    g.strokeStyle = '#f5a524'
    g.fillStyle = '#f5a524'
    g.lineWidth = 2
    g.beginPath()
    g.moveTo(polygonPoints.value[0].x, polygonPoints.value[0].y)
    for (let i = 1; i < polygonPoints.value.length; i++)
      g.lineTo(polygonPoints.value[i].x, polygonPoints.value[i].y)
    g.stroke()
    for (const p of polygonPoints.value) {
      g.beginPath()
      g.arc(p.x, p.y, 3, 0, Math.PI * 2)
      g.fill()
    }
  }

  // 画笔掩膜：红色=排除，绿色=恢复
  g.lineCap = 'round'
  g.lineJoin = 'round'
  for (const s of brushStrokes.value) {
    if (!s.points || !s.points.length) continue
    g.strokeStyle = s.erase ? 'rgba(33, 208, 122, .55)' : 'rgba(245, 108, 108, .55)'
    g.fillStyle = g.strokeStyle
    g.lineWidth = s.width
    if (s.points.length === 1) {
      g.beginPath()
      g.arc(s.points[0].x, s.points[0].y, Math.max(1, s.width / 2), 0, Math.PI * 2)
      g.fill()
    } else {
      g.beginPath()
      g.moveTo(s.points[0].x, s.points[0].y)
      for (let i = 1; i < s.points.length; i++) g.lineTo(s.points[i].x, s.points[i].y)
      g.stroke()
    }
  }

  // 特征点
  if (previewPoints.value.length) {
    g.fillStyle = 'rgba(33, 208, 122, .95)'
    const rad = Math.max(1.2, c.width / 260)
    for (const p of previewPoints.value) {
      g.beginPath()
      g.arc(p[0], p[1], rad, 0, Math.PI * 2)
      g.fill()
    }
  }

  // 匹配点十字
  const mx = (params.value.modelX / 100) * (c.width - 1)
  const my = (params.value.modelY / 100) * (c.height - 1)
  const arm = Math.max(8, c.width / 30)
  g.strokeStyle = '#4a9eff'
  g.lineWidth = Math.max(1.5, c.width / 220)
  g.beginPath()
  g.moveTo(mx - arm, my); g.lineTo(mx + arm, my)
  g.moveTo(mx, my - arm); g.lineTo(mx, my + arm)
  g.stroke()
  g.strokeStyle = '#ffffff'
  g.lineWidth = 1.5
  g.beginPath()
  g.arc(mx, my, Math.max(5, c.width / 55), 0, Math.PI * 2)
  g.stroke()
}

function pointFromEvent(e) {
  const c = canvas.value
  const r = c.getBoundingClientRect()
  return {
    x: Math.max(0, Math.min(c.width - 1, (e.clientX - r.left) * c.width / r.width)),
    y: Math.max(0, Math.min(c.height - 1, (e.clientY - r.top) * c.height / r.height))
  }
}

function onDown(e) {
  if (!img.value || e.button !== 0) return
  const p = pointFromEvent(e)
  if (tool.value === 'point') {
    params.value.modelX = (p.x / Math.max(1, canvas.value.width - 1)) * 100
    params.value.modelY = (p.y / Math.max(1, canvas.value.height - 1)) * 100
    return
  }
  if (tool.value === 'polygon') {
    polygonPoints.value.push(p)
    return
  }
  if (tool.value === 'brush' || tool.value === 'erase') {
    const stroke = {
      erase: tool.value === 'erase',
      width: Math.max(1, Math.round(brushSize.value)),
      points: [p]
    }
    brushStrokes.value.push(stroke)
    drag.value = { stroke }
    redraw()
    return
  }
  drag.value = { start: p, rect: { x: p.x, y: p.y, w: 0, h: 0 } }
}

function onMove(e) {
  if (!drag.value) return
  const p = pointFromEvent(e)
  if (drag.value.stroke) {
    drag.value.stroke.points.push(p)
    redraw()
    return
  }
  const s = drag.value.start
  drag.value.rect = {
    x: Math.min(s.x, p.x), y: Math.min(s.y, p.y),
    w: Math.abs(p.x - s.x), h: Math.abs(p.y - s.y)
  }
  redraw()
}

function onUp() {
  if (!drag.value) return
  if (drag.value.stroke) {
    drag.value = null
    redraw()
    return
  }
  const r = drag.value.rect
  drag.value = null
  if (r && r.w >= 4 && r.h >= 4) {
    maskRects.value.push({
      x: Math.round(r.x), y: Math.round(r.y),
      w: Math.round(r.w), h: Math.round(r.h)
    })
  }
  redraw()
}

function finishPolygon() {
  if (polygonPoints.value.length >= 3) {
    maskPolygons.value.push({ points: polygonPoints.value.slice() })
  }
  polygonPoints.value = []
  redraw()
}

function clearMask() {
  maskRects.value = []
  maskPolygons.value = []
  polygonPoints.value = []
  brushStrokes.value = []
}

function trainingParams() {
  return {
    thresholdMode: params.value.thresholdMode,
    contrast: Math.round(params.value.contrast),
    chainMode: params.value.chainMode,
    minChain: Math.round(params.value.minChain),
    polarity: params.value.polarity,
    speed: Math.round(params.value.speed),
    feature: Math.round(params.value.feature),
    modelX: params.value.modelX,
    modelY: params.value.modelY
  }
}

function requestBody(save) {
  return {
    asset: selectedAsset.value,
    params: trainingParams(),
    maskRects: maskRects.value.map(r => [r.x, r.y, r.w, r.h]),
    maskPolygons: maskPolygons.value.map(p => p.points.map(pt => [pt.x, pt.y])),
    maskStrokes: brushStrokes.value.map(s => ({
      erase: s.erase,
      width: s.width,
      points: s.points.map(p => [p.x, p.y])
    })),
    modelName: modelName.value,
    save
  }
}

async function preview() {
  if (!selectedAsset.value) {
    ElMessage.warning('请先选择参考模板')
    return
  }
  previewing.value = true
  try {
    const res = await api.post('/api/contour/train', requestBody(false))
    trainStats.value = res.stats
    previewPoints.value = res.stats.preview || []
    redraw()
    ElMessage.success(`特征点 ${res.stats.points} 个 · 金字塔 ${res.stats.levels} 层`)
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    previewing.value = false
  }
}

async function saveModel() {
  if (!selectedAsset.value) {
    ElMessage.warning('请先选择参考模板')
    return
  }
  if (state.locked) {
    ElMessage.warning('当前是只读演示方案，请先新建或另存方案')
    return
  }
  saving.value = true
  try {
    const res = await api.post('/api/contour/train', requestBody(true))
    trainStats.value = res.stats
    previewPoints.value = res.stats.preview || []
    // 参数回写到节点，并选中刚保存的命名模型；modelRev 强制丢掉旧内存模型。
    if (props.node && props.node.data.onParam) {
      const rev = Number(props.node.data.params.modelRev || 0) + 1
      props.node.data.onParam({
        ...trainingParams(),
        asset: selectedAsset.value,
        model: res.stats.modelId || '',
        modelRev: rev
      })
    }
    emit('saved', res.stats)
    ElMessage.success(`模型已保存：${res.stats.points} 个特征点，${res.stats.levels} 层金字塔`)
    visible.value = false
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <el-dialog
    v-model="visible"
    title="轮廓模板训练"
    width="920px"
    top="5vh"
    align-center
    class="ct-dialog"
    :close-on-click-modal="false"
  >
    <div class="ct-wrap">
      <div class="ct-canvas-wrap">
        <canvas
          ref="canvas"
          class="ct-canvas"
          @mousedown="onDown"
          @mousemove="onMove"
          @mouseup="onUp"
          @mouseleave="onUp"
          @dblclick.prevent="finishPolygon"
          @contextmenu.prevent="finishPolygon"
        ></canvas>
        <div v-if="!selectedAsset" class="ct-empty">请先选择参考模板</div>
        <div class="ct-legend">
          <span><i class="dot pt"></i>特征点</span>
          <span><i class="dot mask"></i>排除区域</span>
          <span><i class="cross"></i>匹配点</span>
        </div>
      </div>

      <div class="ct-side">
        <div class="ct-sec">参考模板</div>
        <div class="ct-field">
          <label>模板资产</label>
          <el-select v-model="selectedAsset" size="small" filterable>
            <el-option
              v-for="t in assetOptions"
              :key="t.id"
              :label="`${t.name}（${t.width}×${t.height}）`"
              :value="t.id"
            />
          </el-select>
        </div>

        <div class="ct-sec">工具</div>
        <el-radio-group v-model="tool" size="small" class="ct-tools">
          <el-radio-button value="point">匹配点</el-radio-button>
          <el-radio-button value="rect">矩形</el-radio-button>
          <el-radio-button value="polygon">多边形</el-radio-button>
          <el-radio-button value="brush">擦除</el-radio-button>
          <el-radio-button value="erase">恢复</el-radio-button>
        </el-radio-group>
        <div class="ct-tip">
          <template v-if="tool === 'point'">在模板图上点击，设置输出位姿的匹配点。</template>
          <template v-else-if="tool === 'rect'">拖拽矩形，红色区域不参与特征提取。</template>
          <template v-else-if="tool === 'polygon'">依次点击顶点，双击/右键闭合多边形排除区域。</template>
          <template v-else-if="tool === 'brush'">按住左键涂抹排除；笔刷大小 {{ brushSize }} px。</template>
          <template v-else>涂抹红色排除区域，把它恢复为有效特征区域。</template>
        </div>
        <el-button
          v-if="tool === 'polygon'"
          size="small"
          :disabled="polygonPoints.length < 3"
          @click="finishPolygon"
        >闭合当前多边形</el-button>
        <div v-if="tool === 'brush' || tool === 'erase'" class="ct-field">
          <label>笔刷大小</label>
          <el-input-number v-model="brushSize" :min="1" :max="120" :step="1"
                           size="small" controls-position="right" />
        </div>

        <div class="ct-sec">训练参数</div>
        <div class="ct-field">
          <label>阈值类型</label>
          <el-select v-model="params.thresholdMode" size="small">
            <el-option label="手动" value="manual" />
            <el-option label="自动（Otsu）" value="auto" />
          </el-select>
        </div>
        <div class="ct-field">
          <label>边缘对比度</label>
          <el-input-number v-model="params.contrast" :min="1" :max="255" :step="1"
                           size="small" controls-position="right"
                           :disabled="params.thresholdMode === 'auto'" />
        </div>
        <div class="ct-field">
          <label>链长模式</label>
          <el-select v-model="params.chainMode" size="small">
            <el-option label="最小长度" value="min" />
            <el-option label="比例" value="ratio" />
          </el-select>
        </div>
        <div class="ct-field">
          <label>最小链长</label>
          <el-input-number v-model="params.minChain" :min="0" :max="200" :step="1"
                           size="small" controls-position="right" />
        </div>
        <div class="ct-field">
          <label>匹配极性</label>
          <el-select v-model="params.polarity" size="small">
            <el-option label="不考虑" value="ignore" />
            <el-option label="考虑明暗" value="consider" />
          </el-select>
        </div>
        <div class="ct-field">
          <label>速度尺度</label>
          <el-input-number v-model="params.speed" :min="1" :max="20" :step="1"
                           size="small" controls-position="right" />
        </div>
        <div class="ct-field">
          <label>特征尺度</label>
          <el-input-number v-model="params.feature" :min="1" :max="20" :step="1"
                           size="small" controls-position="right" />
        </div>
        <div class="ct-grid2">
          <div class="ct-field">
            <label>匹配点 X %</label>
            <el-input-number v-model="params.modelX" :min="0" :max="100" :step="1"
                             size="small" controls-position="right" />
          </div>
          <div class="ct-field">
            <label>匹配点 Y %</label>
            <el-input-number v-model="params.modelY" :min="0" :max="100" :step="1"
                             size="small" controls-position="right" />
          </div>
        </div>
        <div class="ct-field">
          <label>模型名称</label>
          <el-input v-model="modelName" size="small" placeholder="例如：支架-A" />
        </div>

        <div v-if="trainStats" class="ct-stats">
          <span>特征点 <b>{{ trainStats.points }}</b></span>
          <span>金字塔 <b>{{ trainStats.levels }}</b> 层</span>
          <span>模板 <b>{{ trainStats.tplW }}×{{ trainStats.tplH }}</b></span>
          <span v-if="maskCount">排除 <b>{{ maskCount }}</b> 处</span>
        </div>
        <div class="ct-actions">
          <el-button size="small" @click="clearMask" :disabled="!maskCount">清空排除</el-button>
          <el-button size="small" :loading="previewing" @click="preview">预览特征点</el-button>
          <el-button size="small" type="primary" :loading="saving" @click="saveModel">保存模型</el-button>
        </div>
      </div>
    </div>
  </el-dialog>
</template>

<style scoped>
.ct-wrap { display: grid; grid-template-columns: 1fr 320px; gap: 14px; align-items: start; }
.ct-canvas-wrap {
  position: relative; min-height: 420px; border-radius: 6px; overflow: hidden;
  background-color: #0b0f15;
  background-image:
    linear-gradient(45deg, #111823 25%, transparent 25%),
    linear-gradient(-45deg, #111823 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, #111823 75%),
    linear-gradient(-45deg, transparent 75%, #111823 75%);
  background-size: 18px 18px;
  background-position: 0 0, 0 9px, 9px -9px, -9px 0;
  border: 1px solid #2a3644;
  display: flex; align-items: center; justify-content: center;
  padding: 10px;
}
.ct-canvas { max-width: 100%; max-height: 62vh; display: block; cursor: crosshair; background: #000; }
.ct-empty {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  color: #7f8b9d; font-size: 13px; pointer-events: none;
}
.ct-legend {
  position: absolute; left: 12px; bottom: 10px; display: flex; gap: 12px;
  padding: 4px 8px; border-radius: 4px; font-size: 10.5px; color: #aab6c8;
  background: rgba(12, 16, 22, .82); border: 1px solid #263140;
}
.ct-legend span { display: inline-flex; align-items: center; gap: 4px; }
.ct-legend .dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
.ct-legend .dot.pt { background: #21d07a; }
.ct-legend .dot.mask { background: #f56c6c; }
.ct-legend .cross { width: 9px; height: 9px; border-left: 1px solid #4a9eff; border-top: 1px solid #4a9eff; display: inline-block; }
.ct-side { display: flex; flex-direction: column; gap: 8px; max-height: 66vh; overflow-y: auto; padding-right: 2px; }
.ct-sec { font-size: 11.5px; color: #8b97a8; margin-top: 2px; padding-left: 6px; border-left: 2px solid #4a9eff; }
.ct-tools { width: 100%; }
.ct-tools :deep(.el-radio-button) { flex: 1; }
.ct-tools :deep(.el-radio-button__inner) { width: 100%; }
.ct-tip { font-size: 10.5px; color: #6f7b8c; line-height: 1.6; padding: 0 2px; }
.ct-field { display: grid; grid-template-columns: 82px minmax(0, 1fr); align-items: center; gap: 8px; }
.ct-field label { font-size: 11px; color: #8b97a8; }
.ct-field :deep(.el-select), .ct-field :deep(.el-input-number) { width: 100%; }
.ct-grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.ct-grid2 .ct-field { grid-template-columns: 1fr; gap: 3px; }
.ct-stats {
  display: flex; flex-wrap: wrap; gap: 8px 12px; margin-top: 4px;
  padding: 7px 9px; border-radius: 5px; background: #111820; border: 1px solid #263140;
  font-size: 10.5px; color: #8b97a8;
}
.ct-stats b { color: #d6e0ee; font-weight: 500; }
.ct-actions { display: flex; gap: 6px; margin-top: 8px; }
.ct-actions .el-button { flex: 1; margin-left: 0; }
</style>
