<script setup>
import { computed, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { state, canvasApi, refreshTemplates, selectedNode } from '../store'
import { api } from '../api'

const tab = ref('ops')
const uploadInput = ref(null)

const groups = computed(() => {
  const map = new Map()
  for (const op of state.operators) {
    if (!map.has(op.category)) map.set(op.category, [])
    map.get(op.category).push(op)
  }
  return [...map.entries()].map(([name, items]) => ({ name, items }))
})

function dragOp(e, op) {
  e.dataTransfer.setData('application/x-op', op.op)
  e.dataTransfer.effectAllowed = 'copy'
}

function dragTpl(e, t) {
  e.dataTransfer.setData('application/x-template', JSON.stringify(t))
  e.dataTransfer.effectAllowed = 'copy'
}

function addOp(op) {
  if (canvasApi.addNode) canvasApi.addNode(op)
}

function useTemplate(t) {
  const node = selectedNode()
  if (node && node.data.op === 'template_match' && node.data.onParam) {
    node.data.onParam({ asset: t.id })
    ElMessage.success(`已应用模板「${t.name}」`)
    return
  }
  if (canvasApi.addTemplateNode) canvasApi.addTemplateNode(t)
}

function startCrop() {
  state.cropping = true
  ElMessage.info('在右侧预览区拖拽框选模板区域')
}

function pickUpload() { uploadInput.value && uploadInput.value.click() }

async function onUpload(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    await api.upload(`/api/templates?name=${encodeURIComponent(f.name)}&group=${encodeURIComponent('默认')}`, f)
    await refreshTemplates()
    ElMessage.success('模板已添加')
  } catch (err) {
    ElMessage.error(err.message)
  }
}

async function removeTpl(t) {
  try {
    await api.del(`/api/templates/${t.id}`)
    await refreshTemplates()
  } catch (err) {
    ElMessage.error(err.message)
  }
}
</script>

<template>
  <aside class="palette">
    <el-tabs v-model="tab">
      <el-tab-pane label="算子" name="ops">
        <div v-for="g in groups" :key="g.name" class="cat">
          <div class="cat-t">{{ g.name }}</div>
          <div
            v-for="op in g.items"
            :key="op.op"
            class="op-item"
            draggable="true"
            @dragstart="dragOp($event, op)"
            @dblclick="addOp(op)"
          >{{ op.title }}</div>
        </div>
        <div v-if="!groups.length" class="tpl-empty">正在加载算子…</div>
      </el-tab-pane>

      <el-tab-pane :label="`模板 ${state.templates.length}`" name="tpl">
        <div class="tpl-actions">
          <button class="ghost" @click="startCrop">框选建模板</button>
          <button class="ghost" @click="pickUpload">上传</button>
          <input ref="uploadInput" type="file" accept="image/*" style="display:none" @change="onUpload" />
        </div>
        <div v-if="state.templates.length" class="tpl-grid">
          <div
            v-for="t in state.templates"
            :key="t.id"
            class="tpl-card"
            draggable="true"
            :title="`${t.name} · ${t.width}×${t.height}`"
            @dragstart="dragTpl($event, t)"
            @click="useTemplate(t)"
          >
            <img :src="`/api/templates/${t.id}/thumb`" alt="" />
            <div class="name">{{ t.name }}</div>
            <span class="del" @click.stop="removeTpl(t)">×</span>
          </div>
        </div>
        <div v-else class="tpl-empty">
          还没有模板。<br />
          先在预览区框选一块区域，或上传一张图片作为模板。
        </div>
      </el-tab-pane>
    </el-tabs>
  </aside>
</template>
