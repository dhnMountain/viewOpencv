<script setup>
import { computed } from 'vue'
import { Handle, Position } from '@vue-flow/core'
import { state } from '../store'

const props = defineProps({
  id: { type: String, required: true },
  data: { type: Object, required: true },
  selected: { type: Boolean, default: false }
})

const primaries = computed(() =>
  (props.data.defs || []).filter(p => p.primary && p.type !== 'asset' && p.control !== 'switch')
)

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
    <Handle type="target" :position="Position.Left" />
    <div class="nd-hd">
      <span class="nd-title">{{ data.title }}</span>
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

      <div v-if="data.op === 'template_match'" class="nd-stat">
        命中 {{ data.outStats && data.outStats.count != null ? data.outStats.count : '—' }}
        <span v-if="data.outStats && data.outStats.best != null"> · 最高 {{ Number(data.outStats.best).toFixed(2) }}</span>
      </div>
      <div v-if="data.outStats && data.outStats.error" class="nd-err">{{ data.outStats.error }}</div>
      <div v-else-if="data.error" class="nd-err">参数或链路错误</div>
    </div>
    <Handle type="source" :position="Position.Right" />
  </div>
</template>
