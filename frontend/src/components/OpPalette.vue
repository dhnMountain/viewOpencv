<script setup>
import { computed, nextTick, onMounted, ref, watch, watchEffect } from 'vue'
import { ElMessage } from 'element-plus'
import { Grid, Files, Star, StarFilled, Camera, Search, Delete, ArrowRight } from '@element-plus/icons-vue'
import { state, nodes, canvasApi, refreshTemplates, refreshSources, selectedNode } from '../store'
import { api } from '../api'
import { iconOf, CATEGORY_ICONS } from '../opIcons'

const tab = ref('ops')
const LIB_TABS = [
  { value: 'source', label: '数据源' },
  { value: 'template', label: '模板' },
  { value: 'mask', label: '掩膜' }
]
const libTab = ref('source')
const filteredTemplates = computed(() =>
  (state.templates || []).filter(t => (t.kind || 'template') === libTab.value))
const libCount = computed(() => (state.templates || []).length + (state.sources || []).length)
const sourceInput = ref(null)
// 首次使用默认展开工具树（VisionMaster 风格）；用户手动收起后记住选择
const storedPin = localStorage.getItem('vn.palettePin')
const pinned = ref(storedPin === null ? true : storedPin === '1')
const uploadInput = ref(null)
const query = ref('')

watchEffect(() => localStorage.setItem('vn.palettePin', pinned.value ? '1' : '0'))

// 全部分类（左侧图标条始终显示完整分类，不随搜索收缩）
const allGroups = computed(() => {
  const map = new Map()
  for (const op of state.operators) {
    if (!map.has(op.category)) map.set(op.category, [])
    map.get(op.category).push(op)
  }
  return [...map.entries()].map(([name, items]) => ({ name, items }))
})

// 关键词匹配标题、算子 id、分类名，输入「阈值」也能命中「二值化」
const groups = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return allGroups.value
  return allGroups.value
    .map(g => ({
      name: g.name,
      items: g.items.filter(op => `${op.title} ${op.op} ${g.name}`.toLowerCase().includes(q))
    }))
    .filter(g => g.items.length)
})

const total = computed(() => groups.value.reduce((n, g) => n + g.items.length, 0))

// 分类折叠：默认全部展开；搜索时强制展开，避免结果被藏起来
const collapsed = ref(new Set())
function isCollapsed(name) { return !query.value && collapsed.value.has(name) }
function toggleCat(name) {
  const next = new Set(collapsed.value)
  if (next.has(name)) next.delete(name)
  else next.add(name)
  collapsed.value = next
}

// 点左侧分类图标 = 滚动到该分类位置并短暂高亮，不改动搜索条件
const listRef = ref(null)
const flashCat = ref('')

function jumpTo(name) {
  tab.value = 'ops'
  query.value = ''
  const next = new Set(collapsed.value)
  next.delete(name)
  collapsed.value = next
  nextTick(() => {
    const box = listRef.value
    if (!box) return
    const el = box.querySelector(`.cat[data-cat="${name}"]`)
    if (!el) return
    box.scrollTo({ top: Math.max(0, el.offsetTop - 2), behavior: 'smooth' })
    flashCat.value = name
    setTimeout(() => { if (flashCat.value === name) flashCat.value = '' }, 1200)
  })
}

// 分类图标缺失时退回 Grid 组件（而不是字符串）：字符串会被 <component :is>
// 当成 HTML 标签名去 createElement('•')，抛 InvalidCharacterError 导致整个算子列表渲染中止
function catIcon(name) { return CATEGORY_ICONS[name] || Grid }

function dragOp(e, op) {
  e.dataTransfer.setData('application/x-op', op.op)
  e.dataTransfer.effectAllowed = 'copy'
}

function dragSource(e) {
  e.dataTransfer.setData('application/x-source', '1')
  e.dataTransfer.effectAllowed = 'copy'
}

function dragTpl(e, t) {
  if ((t.kind || 'template') !== 'template') {
    e.preventDefault()
    ElMessage.info('掩膜资产请在节点参数的「模板与资产」中选择')
    return
  }
  e.dataTransfer.setData('application/x-template', JSON.stringify(t))
  e.dataTransfer.effectAllowed = 'copy'
}

function addOp(op) {
  if (canvasApi.addNode) canvasApi.addNode(op)
}

function addSource() {
  if (canvasApi.addSourceNode) canvasApi.addSourceNode()
}

function useTemplate(t) {
  if ((t.kind || 'template') !== 'template') {
    ElMessage.info('掩膜资产请在节点参数的「模板与资产」中选择')
    return
  }
  const node = selectedNode()
  const matchOps = ['template_match', 'contour_match']
  if (node && matchOps.includes(node.data.op) && node.data.onParam) {
    node.data.onParam({ asset: t.id })
    ElMessage.success(`已应用模板「${t.name}」`)
    return
  }
  if (canvasApi.addTemplateNode) canvasApi.addTemplateNode(t)
}

function startCrop() {
  if (libTab.value !== 'template') {
    ElMessage.info('框选建模板只用于「模板」类型；掩膜请在训练对话框里绘制')
    return
  }
  const s = state.source || {}
  if (!s.type || s.type === 'none') {
    ElMessage.warning('请先在画布上添加数据源节点并载入图片或视频')
    return
  }
  state.cropNodeId = ''
  state.cropMode = 'template-rect'
  state.cropping = true
  state.previewRequest++     // 让右侧预览面板自动展开
  ElMessage.info('在右侧预览图上按住左键拖拽框选，松开后命名')
}

function pickUpload() { uploadInput.value && uploadInput.value.click() }

async function onUpload(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const kind = libTab.value === 'mask' ? 'mask' : 'template'
    const kindLabel = kind === 'mask' ? '掩膜' : '模板'
    await api.upload(
      `/api/templates?name=${encodeURIComponent(f.name)}&group=${encodeURIComponent(kindLabel)}&kind=${encodeURIComponent(kind)}`,
      f
    )
    await refreshTemplates()
    ElMessage.success(`${kindLabel}已添加`)
  } catch (err) {
    ElMessage.error(err.message)
  }
}

async function removeTpl(t) {
  try {
    await api.del(`/api/templates/${t.id}`)
    await refreshTemplates()
    ElMessage.success('模板已删除')
  } catch (err) {
    ElMessage.error(err.message)
  }
}

/* ---------------- 数据源库 ---------------- */
async function ensureSourceNode(name) {
  let node = nodes.value.find(n => n.type === 'source')
  if (!node && canvasApi.addSourceNode) {
    canvasApi.addSourceNode()
    await nextTick()
    node = nodes.value.find(n => n.type === 'source')
  }
  if (node) {
    node.data.name = name
    node.data.error = false
  }
}

async function useSource(s) {
  try {
    const res = await api.post('/api/sources/open', { name: s.name, type: s.type })
    state.source = res
    await ensureSourceNode(s.name)
    state.previewRequest++
    ElMessage.success(`已加载数据源 ${s.name}`)
  } catch (err) {
    ElMessage.error(err.message)
  }
}

async function removeSource(s) {
  try {
    await api.del(`/api/sources?name=${encodeURIComponent(s.name)}&type=${encodeURIComponent(s.type)}`)
    await refreshSources()
    ElMessage.success('数据源已删除')
  } catch (err) {
    ElMessage.error(err.message)
  }
}

function pickSource() { sourceInput.value && sourceInput.value.click() }

function sourceMeta(s) {
  const type = s.type === 'video' ? '视频' : '图片'
  const dim = s.width ? ` · ${s.width}×${s.height}` : ''
  const size = s.size ? ` · ${(s.size / 1048576).toFixed(1)} MB` : ''
  return `${s.name} · ${type}${dim}${size}`
}

async function onSourceUpload(e) {
  const f = e.target.files && e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    const res = await api.upload(`/api/source/upload?name=${encodeURIComponent(f.name)}`, f)
    state.source = res
    await ensureSourceNode(f.name)
    await refreshSources()
    state.previewRequest++
    ElMessage.success(`数据源已添加：${f.name}`)
  } catch (err) {
    ElMessage.error(err.message)
  }
}

watch(libTab, v => {
  if (v === 'source') refreshSources().catch(() => {})
})
onMounted(() => { refreshSources().catch(() => {}) })
</script>

<template>
  <aside class="palette" :class="{ pinned, open: tab }">
    <!-- 收起时的图标条 -->
    <div class="rail">
      <el-tooltip content="算子库" placement="right" :show-after="260" :offset="10">
        <button class="rail-btn" :class="{ active: tab === 'ops' }" @click="tab = 'ops'">
          <el-icon><Grid /></el-icon>
        </button>
      </el-tooltip>

      <div class="rail-cats">
        <el-tooltip
          v-for="g in allGroups"
          :key="g.name"
          :content="`${g.name} · ${g.items.length} 个`"
          placement="right"
          :show-after="260"
          :offset="10"
        >
          <span
            class="rail-cat"
            :class="{ active: flashCat === g.name }"
            @click="jumpTo(g.name)"
          ><el-icon><component :is="catIcon(g.name)" /></el-icon></span>
        </el-tooltip>
      </div>

      <div class="rail-spacer"></div>

      <el-tooltip :content="`样本库 · ${libCount} 个`" placement="right" :show-after="260" :offset="10">
        <button class="rail-btn" :class="{ active: tab === 'tpl' }" @click="tab = 'tpl'">
          <el-icon><Files /></el-icon>
          <span v-if="libCount" class="rail-badge">{{ libCount }}</span>
        </button>
      </el-tooltip>
      <el-tooltip :content="pinned ? '取消固定' : '固定展开'" placement="right" :show-after="260" :offset="10">
        <button class="rail-btn pin" :class="{ on: pinned }" @click="pinned = !pinned">
          <el-icon><StarFilled v-if="pinned" /><Star v-else /></el-icon>
        </button>
      </el-tooltip>
    </div>

    <!-- 悬浮 / 固定时展开的面板 -->
    <div class="panel">
      <div class="panel-hd">
        <span>{{ tab === 'ops' ? '算子库' : '样本库' }}</span>
        <span class="hd-sub">{{ tab === 'ops'
          ? (query ? `${total} / ${state.operators.length} 个` : `${state.operators.length} 个`)
          : (libTab === 'source' ? `${state.sources.length} 个` : `${filteredTemplates.length} 个`) }}</span>
        <el-tooltip :content="pinned ? '点击切换为悬浮显示' : '点击切换为固定显示'" placement="bottom" :show-after="300">
          <button
            class="pin-toggle"
            :class="{ on: pinned }"
            @click="pinned = !pinned"
          >
            <el-icon><StarFilled v-if="pinned" /><Star v-else /></el-icon>
            {{ pinned ? '固定' : '悬浮' }}
          </button>
        </el-tooltip>
      </div>

      <div v-if="tab === 'ops'" class="panel-body is-ops">
        <el-input
          v-model="query"
          class="op-search"
          size="small"
          placeholder="搜索算子 / 分类，如 阈值"
          clearable
          :prefix-icon="Search"
        />

        <div ref="listRef" class="op-list">
          <div v-if="!query" class="cat" data-cat="数据源">
            <div class="cat-t static">
              <el-icon class="cat-ico"><Camera /></el-icon>
              <span class="cat-name">数据源</span>
              <span class="cat-count">1</span>
            </div>
            <div class="cat-items">
              <el-tooltip content="拖入画布，或在画布上添加数据源节点" placement="right" :show-after="500" :offset="12">
                <div
                  class="op-item src"
                  draggable="true"
                  @dragstart="dragSource"
                  @dblclick="addSource"
                >
                  <el-icon class="ico"><Camera /></el-icon>
                  <span class="nm">图片 / 视频源</span>
                  <span class="tag">拖入</span>
                </div>
              </el-tooltip>
            </div>
          </div>

          <div
            v-for="g in groups"
            :key="g.name"
            class="cat"
            :class="{ flash: flashCat === g.name, collapsed: isCollapsed(g.name) }"
            :data-cat="g.name"
          >
            <div class="cat-t" @click="toggleCat(g.name)">
              <el-icon class="cat-chev" :class="{ open: !isCollapsed(g.name) }">
                <ArrowRight />
              </el-icon>
              <el-icon class="cat-ico"><component :is="catIcon(g.name)" /></el-icon>
              <span class="cat-name">{{ g.name }}</span>
              <span class="cat-count">{{ g.items.length }}</span>
            </div>
            <div v-show="!isCollapsed(g.name)" class="cat-items">
              <el-tooltip
                v-for="op in g.items"
                :key="op.op"
                :content="`${op.title} · ${op.op}`"
                placement="right"
                :show-after="600"
                :offset="12"
              >
                <div
                  class="op-item"
                  draggable="true"
                  @dragstart="dragOp($event, op)"
                  @dblclick="addOp(op)"
                >
                  <el-icon class="ico"><component :is="iconOf(op.op, op.category)" /></el-icon>
                  <span class="nm">{{ op.title }}</span>
                </div>
              </el-tooltip>
            </div>
          </div>
          <div v-if="query && !groups.length" class="tpl-empty">
            没有匹配「{{ query }}」的算子
          </div>
          <div v-else-if="!state.operators.length" class="tpl-empty">正在加载算子…</div>
        </div>
      </div>

      <div v-else class="panel-body">
        <el-radio-group v-model="libTab" size="small" class="tpl-kind-tabs">
          <el-radio-button v-for="k in LIB_TABS" :key="k.value" :value="k.value">
            {{ k.label }}
          </el-radio-button>
        </el-radio-group>

        <template v-if="libTab === 'source'">
          <div class="tpl-actions">
            <el-button size="small" @click="pickSource">上传数据源</el-button>
            <input ref="sourceInput" type="file" accept="image/*,video/*" style="display:none" @change="onSourceUpload" />
          </div>
          <div v-if="state.sources.length" class="tpl-grid">
            <el-tooltip
              v-for="s in state.sources"
              :key="s.type + ':' + s.name"
              :content="sourceMeta(s)"
              placement="right"
              :show-after="500"
              :offset="12"
            >
              <div class="tpl-card" @click="useSource(s)">
                <img :src="`/api/sources/thumb?type=${s.type}&name=${encodeURIComponent(s.name)}`" alt="" />
                <div class="name">{{ s.name }}</div>
                <span class="tpl-kind-badge">{{ s.type === 'video' ? '视频' : '图片' }}</span>
                <el-tooltip content="删除数据源" placement="top" :show-after="400">
                  <el-button class="del" size="small" text :icon="Delete" @click.stop="removeSource(s)" />
                </el-tooltip>
              </div>
            </el-tooltip>
          </div>
          <div v-else class="tpl-empty">
            还没有数据源。<br />
            生成示例或上传图片/视频后会自动加入数据源库；点击卡片即可重新载入。
          </div>
        </template>

        <template v-else>
          <div class="tpl-actions">
            <el-button v-if="libTab === 'template'" size="small" @click="startCrop">框选建模板</el-button>
            <el-button size="small" @click="pickUpload">上传{{ libTab === 'mask' ? '掩膜' : '模板' }}</el-button>
            <input ref="uploadInput" type="file" accept="image/*" style="display:none" @change="onUpload" />
          </div>
          <div v-if="filteredTemplates.length" class="tpl-grid">
            <el-tooltip
              v-for="t in filteredTemplates"
              :key="t.id"
              :content="`${t.name} · ${t.width}×${t.height}`"
              placement="right"
              :show-after="500"
              :offset="12"
            >
              <div
                class="tpl-card"
                :draggable="(t.kind || 'template') === 'template'"
                @dragstart="dragTpl($event, t)"
                @click="useTemplate(t)"
              >
                <img :src="`/api/templates/${t.id}/thumb`" alt="" />
                <div class="name">{{ t.name }}</div>
                <span class="tpl-kind-badge">{{ (t.kind || 'template') === 'mask' ? '掩膜' : '模板' }}</span>
                <el-tooltip content="删除资产（内置示例删除后可重新生成）" placement="top" :show-after="400">
                  <el-button class="del" size="small" text :icon="Delete" @click.stop="removeTpl(t)" />
                </el-tooltip>
              </div>
            </el-tooltip>
          </div>
          <div v-else class="tpl-empty">
            还没有{{ libTab === 'mask' ? '掩膜' : '模板' }}。<br />
            <template v-if="libTab === 'template'">先在预览区框选一块区域，或上传一张图片作为模板。</template>
            <template v-else>在轮廓匹配的「训练模板」对话框里绘制后点「保存当前掩膜为资产」，或直接上传黑白掩膜图。</template>
          </div>
        </template>
      </div>
    </div>
  </aside>
</template>
