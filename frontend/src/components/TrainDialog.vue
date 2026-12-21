<script setup>
import { computed, nextTick, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'

const props = defineProps({
  modelValue: { type: Boolean, default: false },
  dataset: { type: Object, default: null },
  activeImage: { type: Object, default: null }
})
const emit = defineEmits(['update:modelValue', 'use-model', 'done'])

const visible = computed({
  get: () => props.modelValue,
  set: (v) => emit('update:modelValue', v)
})

const TASK_LABEL = { detect: '目标检测', classify: '整图分类', segment: '实例分割', pose: '姿态关键点', obb: '旋转框 OBB' }
const TASK_BASE = { detect: 'yolo11n.pt', classify: 'yolo11n-cls.pt', segment: 'yolo11n-seg.pt', pose: 'yolo11n-pose.pt', obb: 'yolo11n-obb.pt' }
const TASK_IMGSZ = { detect: 448, classify: 224, segment: 448, pose: 448, obb: 448 }
const task = computed(() => (props.dataset && props.dataset.task) || 'detect')
const taskLabel = computed(() => TASK_LABEL[task.value] || '目标检测')

const env = ref(null)
const envLoading = ref(false)
const form = reactive({ name: '', epochs: 30, imgsz: 448, batch: 16, device: 'auto', base: 'yolo11n.pt' })
const running = ref(false)
const logs = ref([])
const logBox = ref(null)
const progress = ref({ epoch: 0, epochs: 0, map50: 0, map5095: 0, top1: 0, top5: 0 })
const stageText = ref('')
const result = ref(null)
const errorMsg = ref('')
const elapsed = ref(0)
let unsub = null
let timer = null

const dsStats = computed(() => {
  const imgs = (props.dataset && props.dataset.images) || []
  const cls = (props.dataset && props.dataset.classes) || []
  return { images: imgs.length, labeled: imgs.filter(i => (i.boxCount || 0) > 0).length, classes: cls.length }
})
const envText = computed(() => {
  if (envLoading.value) return '正在检测 Python 训练环境…'
  if (!env.value) return ''
  if (!env.value.ok) return env.value.error || '训练环境不可用'
  return `Python ${env.value.python} · ultralytics ${env.value.ultralytics} · ${env.value.cuda ? 'CUDA 可用' : 'CPU（训练较慢）'}`
})
const percent = computed(() => {
  if (result.value) return 100
  const { epoch, epochs } = progress.value
  return epochs > 0 ? Math.min(99, Math.round((epoch / epochs) * 100)) : 0
})

function fmt(v) {
  const n = Number(v)
  return Number.isFinite(n) ? n.toFixed(3) : '—'
}
const resultMetrics = computed(() => {
  const r = result.value
  if (!r) return []
  const m = r.metrics || {}
  const t = r.task || task.value
  if (t === 'classify') {
    return [
      { label: 'Top-1', value: fmt(m.top1) },
      { label: 'Top-5', value: fmt(m.top5) },
      { label: '类别数', value: String((r.classes || []).length) }
    ]
  }
  return [
    { label: 'mAP50', value: fmt(m.map50) },
    { label: 'mAP50-95', value: fmt(m.map5095) },
    { label: 'P · R', value: `${fmt(m.precision)} · ${fmt(m.recall)}` }
  ]
})
const trainTip = computed(() => {
  if (task.value === 'classify') return '训练前自动导出分类数据集（每类按 80/20 切分到 train/val）；完成后导出 ONNX + sidecar 并注册到模型库。'
  if (task.value === 'segment') return '训练前自动导出 YOLO 分割多边形标注（80/20 切分）；完成后导出 ONNX + sidecar 并注册到模型库。'
  if (task.value === 'pose') return '训练前自动导出姿态关键点标注（含 kpt_shape，关闭左右翻转）；完成后导出 ONNX + sidecar 并注册到模型库。'
  if (task.value === 'obb') return '训练前自动导出旋转框四角点标注（80/20 切分）；完成后导出 ONNX + sidecar 并注册到模型库。'
  return '训练前自动导出 YOLO 数据集（80/20 切分）；完成后自动导出 ONNX + sidecar 并注册到模型库。'
})
function appendLog(text, stream) {
  logs.value.push({ text: String(text || ''), stream: stream || 'stdout' })
  if (logs.value.length > 600) logs.value.splice(0, logs.value.length - 600)
  nextTick(() => {
    if (logBox.value) logBox.value.scrollTop = logBox.value.scrollHeight
  })
}
function stopTimer() {
  if (timer) { clearInterval(timer); timer = null }
}

async function checkEnv() {
  envLoading.value = true
  try {
    if (!window.vnTrain) {
      env.value = { ok: false, error: '仅 Electron 桌面端支持训练' }
    } else {
      env.value = await window.vnTrain.checkEnv()
    }
  } catch (e) {
    env.value = { ok: false, error: '环境检测失败: ' + (e.message || e) }
  } finally {
    envLoading.value = false
  }
}

function resetOnOpen() {
  logs.value = []
  result.value = null
  errorMsg.value = ''
  running.value = false
  stageText.value = ''
  elapsed.value = 0
  progress.value = { epoch: 0, epochs: Number(form.epochs) || 0, map50: 0, map5095: 0, top1: 0, top5: 0 }
  stopTimer()
  const dsName = (props.dataset && props.dataset.name) || '模型'
  const stamp = new Date().toTimeString().slice(0, 5).replace(':', '')
  const t = task.value
  // 示例数据集：默认模型名固定为「示例·xxx v1」，与生成示例弹窗的模型匹配规则一致
  if (dsName.startsWith('示例·')) {
    form.name = `${dsName} v1`
  } else {
    form.name = `${dsName}_${t}_${stamp}`
  }
  form.epochs = 30
  form.imgsz = TASK_IMGSZ[t] || 448
  form.batch = 16
  form.device = 'auto'
  form.base = TASK_BASE[t] || 'yolo11n.pt'
  checkEnv()
}

function onEvent(ev) {
  if (!ev || !ev.type) return
  if (ev.type === 'log') {
    appendLog(ev.text, ev.stream)
  } else if (ev.type === 'stage') {
    stageText.value = ev.text || ''
    appendLog(ev.text || '')
  } else if (ev.type === 'epoch') {
    progress.value = Object.assign({}, progress.value, {
      epoch: ev.epoch || 0, epochs: ev.epochs || 0,
      map50: ev.map50 || 0, map5095: ev.map5095 || 0,
      top1: ev.top1 || 0, top5: ev.top5 || 0
    })
  } else if (ev.type === 'done') {
    running.value = false
    stopTimer()
    result.value = ev
    stageText.value = '训练完成'
    appendLog(`训练完成：${ev.name || ev.modelId}（${ev.durationSec}s）`)
    window.dispatchEvent(new Event('vn:ai-models-changed'))
    emit('done', ev)
  } else if (ev.type === 'error') {
    running.value = false
    stopTimer()
    errorMsg.value = ev.message || '训练失败'
    appendLog('错误：' + errorMsg.value, 'stderr')
  } else if (ev.type === 'cancelled') {
    running.value = false
    stopTimer()
    stageText.value = '已取消'
    appendLog('训练已取消')
  }
}

async function start() {
  if (running.value) return
  if (!props.dataset) {
    ElMessage.warning('没有可训练的数据集')
    return
  }
  if (env.value && env.value.ok === false) {
    ElMessage.warning('训练环境不可用：' + (env.value.error || ''))
    return
  }
  const name = String(form.name || '').trim()
  if (!name) {
    ElMessage.warning('请填写模型名称')
    return
  }
  if (!window.vnTrain) {
    errorMsg.value = '仅 Electron 桌面端支持训练'
    return
  }
  result.value = null
  errorMsg.value = ''
  logs.value = []
  progress.value = { epoch: 0, epochs: Number(form.epochs) || 0, map50: 0, map5095: 0, top1: 0, top5: 0 }
  stageText.value = '正在启动训练…'
  try {
    const res = await window.vnTrain.start({
      datasetId: props.dataset.id,
      task: task.value,
      name,
      epochs: form.epochs,
      imgsz: form.imgsz,
      batch: form.batch,
      device: form.device,
      base: form.base
    })
    if (!res || !res.ok) {
      errorMsg.value = (res && res.error) || '启动训练失败'
      stageText.value = ''
      ElMessage.error(errorMsg.value)
      return
    }
    running.value = true
    elapsed.value = 0
    const t0 = Date.now()
    stopTimer()
    timer = setInterval(() => { elapsed.value = Math.round((Date.now() - t0) / 1000) }, 1000)
  } catch (e) {
    errorMsg.value = '启动训练失败: ' + (e.message || e)
    stageText.value = ''
    ElMessage.error(errorMsg.value)
  }
}

async function cancel() {
  if (!running.value || !window.vnTrain) return
  try { await window.vnTrain.cancel() } catch (e) { /* ignore */ }
}

function useModel() {
  if (!result.value) return
  emit('use-model', {
    modelId: result.value.modelId,
    modelName: result.value.name || form.name,
    task: result.value.task || task.value,
    imgsz: result.value.imgsz || form.imgsz,
    classes: result.value.classes || [],
    labels: result.value.labels || result.value.classes || [],
    kptNames: result.value.kptNames || []
  })
  visible.value = false
}

watch(() => props.modelValue, (v) => {
  if (v) resetOnOpen()
})

if (window.vnTrain) {
  unsub = window.vnTrain.onEvent(onEvent)
}
onBeforeUnmount(() => {
  stopTimer()
  if (unsub) unsub()
})
</script>

<template>
  <el-dialog
    v-model="visible"
    title="训练模型"
    width="760px"
    align-center
    :close-on-click-modal="false"
    :close-on-press-escape="!running"
    :show-close="!running"
  >
    <div class="td-wrap">
      <div class="td-head">
        <span class="td-ds">{{ dataset ? dataset.name : '—' }} · {{ taskLabel }}（YOLO11n）</span>
        <span class="td-env" :class="{ bad: env && env.ok === false }">{{ envText }}</span>
      </div>
      <div class="td-grid">
        <div class="td-panel">
          <div class="td-sec-t">训练配置</div>
          <div class="td-form">
            <label>数据集</label>
            <div class="td-val">{{ dataset ? dataset.name : '—' }} · {{ dsStats.images }} 张 · 已标 {{ dsStats.labeled }} · {{ dsStats.classes }} 类</div>
            <label>基础权重</label>
            <div class="td-val">{{ form.base }}</div>
            <label>模型名称</label>
            <el-input v-model="form.name" size="small" :disabled="running" />
            <label>轮数</label>
            <el-input-number v-model="form.epochs" size="small" :min="1" :max="300" :disabled="running" controls-position="right" />
            <label>输入尺寸</label>
            <el-input-number v-model="form.imgsz" size="small" :min="160" :max="1280" :step="32" :disabled="running" controls-position="right" />
            <label>批大小</label>
            <el-input-number v-model="form.batch" size="small" :min="1" :max="64" :disabled="running" controls-position="right" />
            <label>设备</label>
            <el-select v-model="form.device" size="small" :disabled="running">
              <el-option label="自动" value="auto" />
              <el-option label="CPU" value="cpu" />
              <el-option label="GPU 0" value="0" />
            </el-select>
          </div>
          <div class="td-tip">{{ trainTip }}</div>
        </div>
        <div class="td-right">
          <div ref="logBox" class="td-log">
            <div v-for="(l, i) in logs" :key="i" class="td-log-line" :class="{ err: l.stream === 'stderr' }">{{ l.text }}</div>
            <div v-if="!logs.length" class="td-log-empty">{{ running ? '等待训练日志…' : '点击「开始训练」开始' }}</div>
          </div>
          <div v-if="running || result" class="td-progress">
            <el-progress :percentage="percent" :stroke-width="8" :status="result ? 'success' : undefined" />
            <span class="td-progress-meta">
              {{ running ? `epoch ${progress.epoch}/${progress.epochs} · ${elapsed}s` : (result ? `${result.durationSec}s` : '') }}
            </span>
          </div>
          <div v-if="stageText" class="td-stage">{{ stageText }}</div>
          <div v-if="errorMsg" class="td-error">{{ errorMsg }}</div>
          <div v-if="result" class="td-result">
            <div v-for="m in resultMetrics" :key="m.label" class="td-metric">
              <span>{{ m.label }}</span><b>{{ m.value }}</b>
            </div>
          </div>
          <div v-if="result" class="td-registered">模型已注册：{{ result.name }}（{{ (result.classes || []).length }} 类）</div>
        </div>
      </div>
    </div>
    <template #footer>
      <el-button v-if="!running" @click="visible = false">关闭</el-button>
      <el-button v-if="running" @click="cancel">取消训练</el-button>
      <el-button v-if="running" type="primary" loading>训练中…</el-button>
      <el-button v-else type="primary" :disabled="!(env && env.ok)" @click="start">
        {{ errorMsg ? '重新训练' : '开始训练' }}
      </el-button>
      <el-button v-if="result" type="primary" plain @click="useModel">用此模型创建方案</el-button>
    </template>
  </el-dialog>
</template>

<style scoped>
.td-wrap { display: flex; flex-direction: column; gap: 10px; }
.td-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.td-ds { font-size: 12px; color: #c6cddb; }
.td-env { font-size: 11px; color: #8b93a3; }
.td-env.bad { color: #f56c6c; }
.td-grid { display: flex; gap: 12px; }
.td-panel { width: 300px; flex: none; background: #171a21; border: 1px solid #262b36; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
.td-sec-t { font-size: 11px; color: #8b93a3; }
.td-form { display: grid; grid-template-columns: 72px 1fr; gap: 8px 8px; align-items: center; font-size: 12px; }
.td-form label { color: #8b93a3; font-size: 11.5px; }
.td-form .el-input, .td-form .el-input-number, .td-form .el-select { width: 100%; }
.td-val { color: #c6cddb; font-size: 11.5px; line-height: 1.5; }
.td-tip { font-size: 11px; color: #6f7889; line-height: 1.7; }
.td-right { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 8px; }
.td-log {
  height: 208px; overflow: auto; background: #0f1117; border: 1px solid #262b36; border-radius: 8px;
  padding: 8px 10px; font-family: Consolas, "Cascadia Mono", monospace; font-size: 11px; line-height: 1.65;
}
.td-log-line { color: #b9c1cf; white-space: pre-wrap; word-break: break-all; }
.td-log-line.err { color: #f56c6c; }
.td-log-empty { color: #5b6474; }
.td-progress { display: flex; align-items: center; gap: 10px; }
.td-progress .el-progress { flex: 1; }
.td-progress-meta { font-size: 11px; color: #8b93a3; white-space: nowrap; font-variant-numeric: tabular-nums; }
.td-stage { font-size: 11.5px; color: #aeb6c6; }
.td-error { font-size: 11.5px; color: #f56c6c; white-space: pre-wrap; word-break: break-all; }
.td-result { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.td-metric { background: #171a21; border: 1px solid #262b36; border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; gap: 2px; }
.td-metric span { font-size: 11px; color: #8b93a3; }
.td-metric b { font-size: 18px; font-weight: 500; color: #e8eaf0; font-variant-numeric: tabular-nums; }
.td-registered { font-size: 11px; color: #3ddc97; }
</style>
