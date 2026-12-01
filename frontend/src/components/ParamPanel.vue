<script setup>
import { computed } from 'vue'
import { state, nodes } from '../store'

const node = computed(() => nodes.value.find(n => n.id === state.selectedId) || null)
const defs = computed(() => (node.value ? node.value.data.defs || [] : []))

function set(key, value) {
  if (node.value) node.value.data.onParam({ [key]: value })
}
function onDisable(v) {
  if (node.value) node.value.data.onDisable(v)
}
function remove() {
  if (node.value) node.value.data.onRemove()
}
</script>

<template>
  <div class="params">
    <div class="pt">参数</div>

    <template v-if="node">
      <div class="pt">
        <b>{{ node.data.title }}</b>
        <span style="color:#5b6474">#{{ node.id }}</span>
        <el-switch
          size="small"
          :model-value="!node.data.disabled"
          @update:model-value="v => onDisable(!v)"
        />
      </div>

      <div v-for="p in defs" :key="p.key" class="field">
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

      <div v-if="node.data.outStats && Object.keys(node.data.outStats).length" class="field">
        <label>输出统计</label>
        <div style="font-size:11px;color:#8b93a3;line-height:1.8">
          <div v-for="(v, k) in node.data.outStats" :key="k">{{ k }}：{{ v }}</div>
        </div>
      </div>

      <el-button size="small" type="danger" plain class="danger" @click="remove">删除节点</el-button>
    </template>

    <div v-else class="empty">
      选中画布上的节点后，在这里编辑全部参数。<br />
      模板匹配节点可从左侧「模板」页点击套用。
    </div>
  </div>
</template>
