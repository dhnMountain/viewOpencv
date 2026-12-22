<script setup>
import { computed } from 'vue'
import { Handle, Position } from '@vue-flow/core'
import { ArrowRight } from '@element-plus/icons-vue'
import { state } from '../store'
import { iconOf } from '../opIcons'

const props = defineProps({
  id: { type: String, required: true },
  data: { type: Object, required: true },
  selected: { type: Boolean, default: false }
})

const primaries = computed(() =>
  (props.data.defs || []).filter(p =>
    p.primary && !p.hidden && p.type !== 'asset' && p.type !== 'model' && p.control !== 'switch')
)

// 卡片只放主参数，其余在右侧参数面板；这里给出数量提示，避免误以为参数不全。
// 模板资产虽然不在主参数里，但卡片上已有缩略图，不重复计数。
const hiddenCount = computed(() =>
  (props.data.defs || []).filter(p =>
    !p.hidden && !primaries.value.includes(p) && p.type !== 'asset'
  ).length
)

function openParams() {
  state.selectedId = props.id
  state.previewRequest++      // 右侧参数面板自动展开
}

const icon = computed(() => iconOf(props.data.op, props.data.category))

const CAT_COLORS = {
  色彩: '#38bdf8', 增强: '#f59e0b', 滤波: '#22d3ee', 边缘: '#a78bfa',
  形态学: '#34d399', 阈值: '#fbbf24', 分割: '#f472b6', 形状: '#fb923c',
  几何: '#60a5fa', 检测: '#c084fc', 视频: '#2dd4bf', 分析: '#818cf8',
  绘制: '#f87171', 修复: '#facc15', 匹配: '#2f8cff', 定位: '#f43f5e', 复合: '#10b981',
  双图: '#e879f9', 序列: '#94a3b8', 测量: '#f97316', 识别: '#eab308',
  逻辑: '#c084fc', 通信: '#38bdf8', 数据源: '#21d07a'
}
const catColor = computed(() => CAT_COLORS[props.data.category] || '#4a9eff')

// 状态灯：错误 > 命中 > 未命中 > 已运行 > 空闲
const status = computed(() => {
  const s = props.data.outStats
  if (props.data.error || (s && s.error)) return 'error'
  if (s && s.hit === true) return 'hit'
  if (s && s.hit === false) return 'miss'
  if (s) return 'ran'
  return 'idle'
})

const assetMeta = computed(() =>
  state.templates.find(t => t.id === props.data.params.asset) || null
)

function set(key, value) {
  if (state.locked) return   // 默认演示方案只读
  if (props.data.onParam) props.data.onParam({ [key]: value })
}

function fmt(v) {
  if (v === undefined || v === null) return ''
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(2)
  return String(v)
}

// 命中徽标后面的分数细节 + 中文解释（数值右侧的「· 说明」）
const hitDetail = computed(() => {
  const s = props.data.outStats
  if (!s) return ''
  const f = (v, d = 2) => Number(v).toFixed(d)
  switch (props.data.op) {
    case 'template_match': {
      const first = s.items && s.items[0]
      const hit = first && first.angle !== undefined
        ? ` · #1 (${Math.round(first.cx)},${Math.round(first.cy)}) ${f(first.angle, 1)}°` : ''
      return `${s.count} 处 · 最高 ${f(s.best)} · 匹配得分≥阈值${hit}${s.timeout ? ' · 超时，结果不完整' : ''}`
    }
    case 'contour_match': {
      const cov = s.items && s.items[0] && s.items[0].coverage
      return `${s.count} 处 · 最高 ${f(s.best)}${cov ? ' · 覆盖 ' + Math.round(cov * 100) + '%' : ''}`
    }
    case 'feature_match':
    case 'target_locate': {
      const cov = s.items && s.items[0] && s.items[0].coverage
      return `${s.count} 处 · 最高 ${f(s.best)}${cov ? ' · 覆盖 ' + Math.round(cov * 100) + '%' : ''}`
    }
    case 'angle_locate':
      if (s.angleDisplay === undefined) return s.judgeReason || ''
      return `${f(s.angleDisplay, 2)}° · 残差 ${f(s.rms, 2)}px${s.inliers !== undefined ? ' · 内点 ' + s.inliers : ''}`
    case 'calib_transform':
      if (s.xMM === undefined) return s.error || ''
      return `X ${f(s.xMM, 2)}${s.unit || 'mm'} · Y ${f(s.yMM, 2)} · ${f(s.angleWorld, 2)}°`
    case 'robot_output':
      if (s.payload === undefined) return s.error || ''
      if (!s.valid) return '无效位姿，模拟发送停止'
      return `模拟 TX · seq ${s.seq} · X ${f(s.x, 2)} ${s.unit} · Y ${f(s.y, 2)} · ${f(s.angle, 2)}°`
    case 'sift_match': return `内点 ${s.inliers ?? 0}/${s.matched ?? 0} · SIFT 几何一致点`
    case 'yolo_detect': {
      const cls = s.classes && typeof s.classes === 'object'
        ? Object.entries(s.classes).map(([k, v]) => `${k}×${v}`).join(' ')
        : ''
      const b0 = s.boxes && s.boxes[0]
      const pos = b0 ? ` · #1 X ${f(b0.cx, 0)} Y ${f(b0.cy, 0)}` : ''
      const ang = b0 && b0.angle !== undefined ? ` · 角度 ${f(b0.angle, 1)}°` : ''
      return `${s.count} 处${cls ? ' · ' + cls : ''} · 最高 ${f(s.best || 0)} · 置信度${pos}${ang}`
    }
    case 'yolo_seg': {
      const cls = s.classes && typeof s.classes === 'object'
        ? Object.entries(s.classes).map(([k, v]) => `${k}×${v}`).join(' ')
        : ''
      const ratio = s.maxAreaRatio !== undefined
        ? ` · 最大占比 ${(Number(s.maxAreaRatio) * 100).toFixed(1)}%` : ''
      const b0 = s.boxes && s.boxes[0]
      const ang = b0 && b0.angle !== undefined ? ` · 角度 ${f(b0.angle, 1)}°` : ''
      return `${s.count} 处${cls ? ' · ' + cls : ''} · 最高 ${f(s.best || 0)} · 置信度${ratio}${ang}`
    }
    case 'yolo_pose': {
      const cls = s.classes && typeof s.classes === 'object'
        ? Object.entries(s.classes).map(([k, v]) => `${k}×${v}`).join(' ')
        : ''
      const ang = s.angle !== undefined ? ` · 角度 ${f(s.angle, 1)}°` : ''
      return `${s.count} 处${cls ? ' · ' + cls : ''} · 最高 ${f(s.best || 0)}${ang}`
    }
    case 'yolo_obb': {
      const cls = s.classes && typeof s.classes === 'object'
        ? Object.entries(s.classes).map(([k, v]) => `${k}×${v}`).join(' ')
        : ''
      const first = (s.boxes && s.boxes[0]) || null
      const ang = first && first.angle !== undefined ? ` · ${f(first.angle, 0)}°` : ''
      return `${s.count} 处${cls ? ' · ' + cls : ''} · 最高 ${f(s.best || 0)} · 旋转框${ang}`
    }
    case 'yolo_cls': {
      if (s.class === undefined) return s.error || ''
      return `${s.class} · 置信度 ${f(s.confidence || 0)}${s.expected ? ' · 期望 ' + s.expected : ''}`
    }
    case 'shape_match': return `${s.count} 处 · 最高 ${f(s.best, 3)} · 轮廓相似度`
    case 'backproject': return `占比 ${f((s.hitRatio || 0) * 100, 1)}% · 目标颜色覆盖率`
    case 'compare_hist': return `${f(s.score, 3)} · 直方图相关性`
    case 'psnr': return `${f(s.psnr, 1)} dB · 峰值信噪比`
    case 'ssim': return `${f(s.ssim, 4)} · 结构相似度`
    case 'img_hash': return `距离 ${s.hamming}/64 · 汉明距离`
    case 'width_measure':
      if (s.widthPx === undefined) return s.judgeReason || ''
      return `${f(s.widthPx, 1)} px${s.widthMM !== undefined ? ' · ' + f(s.widthMM, 2) + ' mm' : ''}${s.edgeScore !== undefined ? ' · 边缘 ' + f(s.edgeScore, 0) : ''}`
    case 'spacing_measure':
      if (s.count === undefined) return s.judgeReason || ''
      return `${s.count} 个${s.pitchMeanMM !== undefined ? ' · 节距 ' + f(s.pitchMeanMM, 2) + ' mm' : ''}${s.pitchRangeMM !== undefined ? ' · 极差 ' + f(s.pitchRangeMM, 2) + ' mm' : ''}${s.countOk === false ? ' · 数量 NG' : ''}`
    case 'color_sequence':
      if (!s.sequence) return s.judgeReason || ''
      return `${s.sequence}${s.match ? ' · 序列一致' : ' · 第 ' + (Number(s.firstMismatch) + 1) + ' 位错位'}`
    case 'line_line_measure':
      if (s.distancePx === undefined) return s.judgeReason || ''
      return `${f(s.distancePx, 1)} px${s.distanceMM !== undefined ? ' · ' + f(s.distanceMM, 2) + ' mm' : ''} · 夹角 ${f(s.angleDiff, 2)}°`
    case 'parallel_line_measure':
      if (s.distancePx === undefined) return s.judgeReason || ''
      return `${f(s.distancePx, 1)} px${s.distanceMM !== undefined ? ' · ' + f(s.distanceMM, 2) + ' mm' : ''} · 平行度 ${f(s.parallelismPx, 2)} px`
    case 'line_circle_measure':
    case 'point_line_measure':
      if (s.distancePx === undefined) return s.judgeReason || ''
      return `${f(s.distancePx, 1)} px${s.distanceMM !== undefined ? ' · ' + f(s.distanceMM, 2) + ' mm' : ''}`
    case 'circle_circle_measure':
      if (s.centerDistancePx === undefined) return s.judgeReason || ''
      return `圆心距 ${f(s.centerDistancePx, 1)} px${s.centerDistanceMM !== undefined ? ' · ' + f(s.centerDistanceMM, 2) + ' mm' : ''} · 间隙 ${f(s.edgeGapPx, 1)} px`
    case 'point_point_measure':
      if (s.distancePx === undefined) return s.judgeReason || ''
      return `${f(s.distancePx, 1)} px${s.distanceMM !== undefined ? ' · ' + f(s.distanceMM, 2) + ' mm' : ''} · Δ(${f(s.dx, 1)}, ${f(s.dy, 1)})`
    case 'caliper_array':
      if (s.count === undefined) return s.judgeReason || ''
      return `${s.count}/${s.arrayCount ?? s.count} 个${s.widthMeanMM !== undefined ? ' · 均宽 ' + f(s.widthMeanMM, 2) + ' mm' : ''}${s.pitchMeanMM !== undefined ? ' · 节距 ' + f(s.pitchMeanMM, 2) + ' mm' : ''}`
    case 'blob_count': {
      if (s.count === undefined) return s.judgeReason || ''
      const cc = s.colorCounts && Object.entries(s.colorCounts)
        .map(([k, n]) => `${k}:${n}`).join(' ')
      return `${s.count} 个${cc ? ' · ' + cc : ''}`
    }
    case 'gray_compare':
      if (s.ssim === undefined) return s.judgeReason || ''
      return `SSIM ${f(s.ssim, 4)} · 差异 ${s.diffPixels ?? 0}px / ${s.diffRegions ?? 0} 区`
    case 'condition': {
      if (s.value === undefined || s.value === null) return ''
      const v = typeof s.value === 'number' ? fmt(s.value, 3) : String(s.value)
      return `判定值 ${v}`
    }
    default: {
      if (s.judgeValue === undefined || s.judgeValue === null) return ''
      const v = typeof s.judgeValue === 'number' ? fmt(s.judgeValue, 3) : String(s.judgeValue)
      return `${s.judgeReason ? s.judgeReason + ' · ' : ''}判定值 ${v}`
    }
  }
})
</script>

<template>
  <div
    class="op-node"
    :class="{ selected, disabled: data.disabled, error: data.error, locked: state.locked }"
    :style="{ '--cat-color': catColor }"
  >
    <!-- 双输入节点：上下两个入口，in0 走上游主路，in1 走第二条分支 -->
    <template v-if="data.inputCount >= 2">
      <Handle id="in0" type="target" :position="Position.Left" class="in-a" />
      <Handle id="in1" type="target" :position="Position.Left" class="in-b" />
    </template>
    <!-- 单入口显式 id="in0"：方案保存/加载会给边补 targetHandle='in0'，
         handle 无 id 时 Vue Flow 匹配失败导致连线不渲染（表现为"节点未连接"） -->
    <Handle v-else id="in0" type="target" :position="Position.Left" />
    <div class="nd-hd">
      <span class="nd-led" :class="status"></span>
      <span class="nd-title">
        <el-icon class="nd-ico"><component :is="icon" /></el-icon>
        {{ data.title }}
      </span>
      <span v-if="data.inputCount >= 2" class="nd-dual">双入</span>
      <span class="nd-hd-right">
        <span class="nd-id">#{{ id }}</span>
        <span class="nd-ms">{{ data.ms ? data.ms.toFixed(1) + 'ms' : '' }}</span>
      </span>
    </div>
    <div class="nd-body">
      <div v-if="['template_match', 'contour_match', 'feature_match', 'target_locate', 'fast_match', 'high_precision_match'].includes(data.op)" class="nd-tpl nodrag nowheel">
        <img v-if="assetMeta" :src="`/api/templates/${data.params.asset}/thumb`" alt="" />
        <div v-else class="ph">无</div>
        <span class="nm">{{ assetMeta ? assetMeta.name : '未选择模板' }}</span>
      </div>

      <div
        v-for="p in primaries"
        :key="p.key"
        class="nd-row nodrag nowheel"
      >
        <label>{{ p.label }}</label>
        <el-slider
          v-if="p.control === 'slider'"
          size="small"
          :min="p.min"
          :max="p.max"
          :step="p.step"
          :show-tooltip="false"
          :model-value="Number(data.params[p.key])"
          @update:model-value="v => set(p.key, v)"
        />
        <el-select
          v-else-if="p.control === 'select'"
          size="small"
          :model-value="data.params[p.key]"
          @update:model-value="v => set(p.key, v)"
        >
          <el-option v-for="o in p.options" :key="o" :label="o" :value="o" />
        </el-select>
        <el-input-number
          v-else-if="p.control === 'number'"
          size="small"
          :min="p.min"
          :max="p.max"
          :step="p.step"
          controls-position="right"
          :model-value="Number(data.params[p.key])"
          @update:model-value="v => set(p.key, v)"
        />
        <span v-if="p.control === 'slider'" class="nd-val">{{ fmt(data.params[p.key]) }}</span>
      </div>

      <div
        v-if="hiddenCount"
        class="nd-more nodrag"
        @click.stop="openParams"
      >
        还有 {{ hiddenCount }} 个参数
        <el-icon><ArrowRight /></el-icon>
      </div>

      <div
        v-if="data.op === 'robot_output' && data.outStats && data.outStats.payload"
        class="nd-payload nodrag nowheel"
      >
        <div class="nd-payload-hd">
          <span>模拟机器人报文</span>
          <span :class="{ ok: data.outStats.valid, bad: !data.outStats.valid }">
            {{ data.outStats.sent ? (data.outStats.valid ? '已发送' : '无效') : '未发送' }}
          </span>
        </div>
        <pre>{{ data.outStats.payload }}</pre>
      </div>

      <div
        v-if="data.outStats && data.outStats.hit !== undefined"
        class="nd-stat"
        :class="{ miss: data.outStats.hit === false }"
      >
        {{ data.outStats.judgeEnabled ? (data.outStats.ok ? 'OK' : 'NG')
                                       : (data.outStats.hit ? '命中' : '未命中') }}
        <span v-if="hitDetail" class="nd-hit-detail">{{ hitDetail }}</span>
      </div>
      <div v-if="data.outStats && data.outStats.error" class="nd-err">{{ data.outStats.error }}</div>
      <div v-else-if="data.error" class="nd-err">参数或链路错误</div>
    </div>
    <Handle id="out" type="source" :position="Position.Right" />
  </div>
</template>
