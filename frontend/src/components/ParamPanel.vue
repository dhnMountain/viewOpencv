<script setup>
import { computed, onMounted, ref, watch } from 'vue'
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

// 参数分组：模板资产 / 常用 / 高级。高级默认收起，避免轮廓匹配这类算子
// 一打开就是几十行参数；需要时展开即可。
const groups = computed(() => {
  if (!node.value || isSource.value) return []
  // model 由下方“训练模型”下拉专门渲染，不放进通用参数组
  const assets = defs.value.filter(p => p.type === 'asset')
  const primary = defs.value.filter(p => p.type !== 'asset' && p.key !== 'model' && p.primary)
  const advanced = defs.value.filter(p => p.type !== 'asset' && p.key !== 'model' && !p.primary)
  const out = []
  if (assets.length) out.push({ key: 'assets', title: '模板与资产', items: assets, collapsible: false })
  if (primary.length) out.push({ key: 'primary', title: '常用参数', items: primary, collapsible: false })
  if (advanced.length) out.push({ key: 'advanced', title: '高级参数', items: advanced, collapsible: true })
  return out
})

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
onMounted(loadModels)
watch(() => node.value && node.value.id, () => {
  if (node.value && node.value.data.op === 'contour_match') loadModels()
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
const badgeText = computed(() => ({
  idle: '待运行', run: '完成', hit: '命中', miss: '未命中', error: '错误'
}[hitState.value]))

const LABELS = {
  count: '目标数', best: '最高分', topScore: '最高候选分', inliers: '内点数',
  matched: '匹配点数', total: '模板点数', coverage: '覆盖率', inlierRatio: '内点率',
  hitRatio: '覆盖率', score: '分数', psnr: 'PSNR', ssim: 'SSIM', hamming: '汉明距离',
  edgePixels: '边缘像素', whitePixels: '白色像素', maxArea: '最大面积',
  levels: '金字塔层', timedOut: '超时', kpt1: '模板特征点', kpt2: '图像特征点',
  threshold: '阈值', alpha: '系数', mean: '均值', std: '标准差',
  modelPoints: '模型点数', modelLoaded: '模型已加载', tplW: '模板宽', tplH: '模板高',
  points: '特征点数', saved: '已保存', storeKey: '模型编号',
  mmPerPixel: '像素尺寸 mm/px', minCoverage: '最小覆盖率',
  outWidth: '输出宽', outHeight: '输出高', poseNode: '位姿来源',
  layout: '布局', tiles: '拼接目标数', modelId: '模型编号',
  calibApplied: '标定已应用', calibError: '标定错误',
  xU: '去畸变 X', yU: '去畸变 Y', index: '目标序号',
  searchMs: '粗搜耗时 ms', refineMs: '精修耗时 ms',
  nmsMs: 'NMS 耗时 ms', oclUsed: 'OpenCL 粗搜'
}
const ORDER = ['count', 'best', 'topScore', 'matched', 'total', 'coverage',
  'searchMs', 'refineMs', 'nmsMs', 'oclUsed',
  'inliers', 'hitRatio', 'inlierRatio', 'score', 'psnr', 'ssim', 'hamming',
  'edgePixels', 'whitePixels', 'maxArea', 'levels', 'modelPoints', 'modelLoaded',
  'timedOut']
const resultRows = computed(() => {
  const s = stats.value
  if (!s || typeof s !== 'object') return []
  const keys = Object.keys(s).filter(k =>
    typeof s[k] !== 'object' && k !== 'hit' && k !== 'template' && k !== 'error'
  )
  keys.sort((a, b) => {
    const ia = ORDER.indexOf(a), ib = ORDER.indexOf(b)
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)
  })
  return keys.slice(0, 14).map(k => ({ key: k, label: LABELS[k] || k, value: fmtStat(s[k]) }))
})
const itemCount = computed(() => (stats.value && Array.isArray(stats.value.items) ? stats.value.items.length : 0))

function fmtStat(v) {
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
function pickRoi() {
  if (state.locked || !node.value) return
  const sink = state.stats && state.stats.sink
  if (sink && sink !== node.value.id) {
    ElMessage.warning('当前预览是最终输出；ROI 按预览尺寸换算，若后续节点改变尺寸请核对百分比')
  }
  state.cropNodeId = node.value.id
  state.cropping = true
  state.previewRequest++
  ElMessage.info('在右侧预览图上拖拽框选搜索区域；按 Esc 取消')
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
      <el-tooltip
        v-if="node.data.op === 'contour_match'"
        content="训练模板特征并保存模型"
        placement="bottom"
        :show-after="300"
      >
        <button class="pp-train" @click="showTrain = true">训练模板</button>
      </el-tooltip>
      <el-tooltip
        v-if="node.data.op === 'contour_match'"
        content="在预览图上框选搜索区域"
        placement="bottom"
        :show-after="300"
      >
        <button class="pp-roi" @click="pickRoi">ROI</button>
      </el-tooltip>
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
        <div v-if="node.data.op === 'contour_match'" class="p-sec">
          <div class="p-sec-hd">
            <span class="p-sec-t">训练模型</span>
            <span class="p-sec-n">{{ assetModels.length }}</span>
            <button class="p-mini" @click="loadModels">刷新</button>
          </div>
          <div class="p-sec-body">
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
              <img :src="`/api/templates/${selectedModel.assetId}/thumb`" alt="" />
              <div>
                <b>{{ selectedModel.name }}</b>
                <span>{{ selectedModel.points }} 点 · {{ selectedModel.levels }} 层</span>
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
            <div class="p-model-hint">保存模型后自动选中；切换模型会立即重载。</div>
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
                v-if="p.type === 'asset'"
                size="small"
                :model-value="node.data.params[p.key]"
                placeholder="选择模板"
                @update:model-value="v => set(p.key, v)"
              >
                <el-option
                  v-for="t in state.templates"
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
