<script setup>
import { computed } from 'vue'
import { state, nodes } from '../store'

const node = computed(() => nodes.value.find(n => n.id === state.selectedId) || null)
const defs = computed(() => (node.value ? node.value.data.defs || [] : []))
const isSource = computed(() => !!node.value && node.value.type === 'source')

const srcMeta = computed(() => {
  const s = state.source || {}
  if (!s.type || s.type === 'none') return ''
  const kind = s.type === 'video' ? '视频' : '图片'
  const base = `${kind} · ${s.width}×${s.height}`
  if (s.type === 'video') return `${base} · ${s.frameCount || 0} 帧 · ${Math.round(s.fps || 0)}fps`
  return `${base} · ${s.channels || 3} 通道`
})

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
function remove() {
  if (state.locked) return
  if (node.value) node.value.data.onRemove()
}
</script>

<template>
  <div class="params">
    <div class="pt">参数</div>

    <template v-if="node">
      <!-- 数据源节点 -->
      <template v-if="isSource">
        <div class="pt">
          <b>📷 数据源</b>
          <span style="color:#5b6474">#{{ node.id }}</span>
        </div>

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

        <el-button size="small" type="danger" plain class="danger" @click="remove">删除节点</el-button>
      </template>

      <!-- 算子节点 -->
      <template v-else>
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
    </template>

    <div v-else class="empty">
      选中画布上的节点后，在这里编辑全部参数。<br />
      模板匹配节点可从左侧「模板」页点击套用。
    </div>
  </div>
</template>
