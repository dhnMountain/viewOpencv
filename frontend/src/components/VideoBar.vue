<script setup>
import { computed } from 'vue'
import { ElMessage } from 'element-plus'
import { state } from '../store'
import { api } from '../api'

const src = computed(() => state.source || {})
const isVideo = computed(() => src.value.type === 'video')
const frame = computed(() => src.value.frameIndex || 0)
const maxFrame = computed(() => Math.max(1, (src.value.frameCount || 1) - 1))

async function ctl(action, extra = {}) {
  try {
    // toggle 依赖 800ms 轮询的 src.playing，快速连点会基于滞后状态反向；
    // 先乐观翻转本地状态，后端轮询会很快校准
    if (action === 'toggle') {
      state.source = { ...state.source, playing: !state.source.playing }
    }
    await api.post('/api/source/control', { action, ...extra })
    state.source = await api.get('/api/source/state')
  } catch (err) {
    ElMessage.error(err.message)
  }
}
</script>

<template>
  <footer v-if="isVideo" class="vbar">
    <el-button size="small" @click="ctl('toggle')">{{ src.playing ? '暂停' : '播放' }}</el-button>
    <el-button size="small" @click="ctl('step', { delta: -1 })">◀</el-button>
    <el-button size="small" @click="ctl('step', { delta: 1 })">▶</el-button>
    <el-slider
      :model-value="frame"
      :max="maxFrame"
      :show-tooltip="false"
      @change="v => ctl('seek', { frame: v })"
    />
    <span class="meta">{{ frame }} / {{ maxFrame }} · {{ Math.round(src.fps || 0) }}fps</span>
    <el-switch
      :model-value="!!src.loop"
      size="small"
      active-text="循环"
      @update:model-value="v => ctl('loop', { loop: v })"
    />
  </footer>
</template>
