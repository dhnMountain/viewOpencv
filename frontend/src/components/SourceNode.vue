<script setup>
import { computed, ref } from 'vue'
import { Handle, Position } from '@vue-flow/core'
import { ElMessage } from 'element-plus'
import { Camera, Picture, VideoCamera } from '@element-plus/icons-vue'
import { state, refreshSources } from '../store'
import { api } from '../api'

const props = defineProps({
  id: { type: String, required: true },
  data: { type: Object, required: true },
  selected: { type: Boolean, default: false }
})

const input = ref(null)
const busy = ref(false)

const info = computed(() => {
  const s = state.source || {}
  if (!s.type || s.type === 'none') return null
  const name = props.data.name || (s.name || '').split(/[\\/]/).pop() || '未命名'
  return { ...s, name }
})

const isVideo = computed(() => !!info.value && info.value.type === 'video')
const status = computed(() => (props.data.error ? 'error' : (info.value ? 'hit' : 'idle')))

// 源缩略图：后端按当前源编码 JPEG，URL 带版本参数以便缓存失效
const thumbUrl = computed(() => {
  const s = state.source || {}
  if (!s.type || s.type === 'none') return ''
  const v = `${s.name || ''}|${s.width}x${s.height}`
  return `/api/source/thumb?v=${encodeURIComponent(v)}`
})

function pick() { input.value && input.value.click() }

async function onFile(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  busy.value = true
  try {
    const res = await api.upload(`/api/source/upload?name=${encodeURIComponent(f.name)}`, f)
    state.source = res
    props.data.name = f.name
    props.data.error = false
    await refreshSources()
    ElMessage.success(`已加载 ${f.name}`)
  } catch (err) {
    props.data.error = true
    ElMessage.error(err.message)
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="op-node src-node" :class="{ selected, error: data.error }" style="--cat-color:#21d07a">
    <div class="nd-hd">
      <span class="nd-led" :class="status"></span>
      <span class="nd-title">
        <el-icon class="nd-ico"><Camera /></el-icon>
        数据源
      </span>
      <span class="nd-hd-right">
        <span class="nd-id">#{{ id }}</span>
        <span class="nd-ms" v-if="isVideo">{{ Math.round(info.fps || 0) }}fps</span>
      </span>
    </div>
    <div class="nd-body">
      <div class="src-row">
        <div class="src-ico">
          <img v-if="thumbUrl" :src="thumbUrl" class="src-thumb" alt="" />
          <el-icon v-else class="src-ph">
            <VideoCamera v-if="isVideo" />
            <Picture v-else />
          </el-icon>
        </div>
        <div class="src-meta">
          <div class="nm">{{ info ? info.name : '未选择文件' }}</div>
          <div v-if="info" class="sub">
            {{ info.width }}×{{ info.height }}<span v-if="isVideo"> · {{ info.frameCount }} 帧</span>
          </div>
          <div v-else class="sub">支持图片与视频</div>
        </div>
      </div>
      <el-button
        class="nodrag src-btn"
        size="small"
        type="primary"
        plain
        :loading="busy"
        @click="pick"
      >{{ info ? '更换文件' : '选择文件' }}</el-button>
      <input ref="input" type="file" accept="image/*,video/*" style="display:none" @change="onFile" />
    </div>
    <Handle id="out" type="source" :position="Position.Right" />
  </div>
</template>
