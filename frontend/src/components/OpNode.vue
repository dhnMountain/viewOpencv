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
  (props.data.defs || []).filter(p => p.primary && p.type !== 'asset' && p.control !== 'switch')
)

// 卡片只放主参数，其余在右侧参数面板；这里给出数量提示，避免误以为参数不全。
// 模板资产虽然不在主参数里，但卡片上已有缩略图，不重复计数。
const hiddenCount = computed(() =>
  (props.data.defs || []).filter(p =>
    !primaries.value.includes(p) && p.type !== 'asset'
  ).length
)

function openParams() {
  state.selectedId = props.id
  state.previewRequest++      // 右侧参数面板自动展开
}

const icon = computed(() => iconOf(props.data.op, props.data.category))

const assetMeta = computed(() =>
  state.templates.find(t => t.id === props.data.params.asset) || null
)

function set(key, value) {
  if (props.data.onParam) props.data.onParam({ [key]: value })
}

function fmt(v) {
  if (v === undefined || v === null) return ''
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(2)
  return String(v)
}
</script>

<template>
  <div class="op-node" :class="{ selected, disabled: data.disabled, error: data.error }">
    <!-- 双输入节点：上下两个入口，in0 走上游主路，in1 走第二条分支 -->
    <template v-if="data.inputCount >= 2">
      <Handle id="in0" type="target" :position="Position.Left" class="in-a" />
      <Handle id="in1" type="target" :position="Position.Left" class="in-b" />
    </template>
    <Handle v-else type="target" :position="Position.Left" />
    <div class="nd-hd">
      <span class="nd-title">
        <el-icon class="nd-ico"><component :is="icon" /></el-icon>
        {{ data.title }}
      </span>
      <span v-if="data.inputCount >= 2" class="nd-dual">双入</span>
      <span class="nd-ms">{{ data.ms ? data.ms.toFixed(1) + 'ms' : '' }}</span>
    </div>
    <div class="nd-body">
      <div v-if="data.op === 'template_match'" class="nd-tpl nodrag nowheel">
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
        v-if="data.op === 'template_match'"
        class="nd-stat"
        :class="{ miss: data.outStats && data.outStats.count === 0 }"
      >
        <template v-if="data.outStats && data.outStats.count">
          命中 {{ data.outStats.count }} · 最高 {{ Number(data.outStats.best || 0).toFixed(2) }}
        </template>
        <template v-else-if="data.outStats && data.outStats.count === 0">
          未命中 · 最高 {{ Number(data.outStats.topScore || 0).toFixed(2) }}
        </template>
        <template v-else>命中 —</template>
      </div>
      <div v-if="data.outStats && data.outStats.error" class="nd-err">{{ data.outStats.error }}</div>
      <div v-else-if="data.error" class="nd-err">参数或链路错误</div>
    </div>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>
