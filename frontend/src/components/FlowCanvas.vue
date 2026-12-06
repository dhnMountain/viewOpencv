<script setup>
import { onMounted, onBeforeUnmount, watch, nextTick } from 'vue'
import { VueFlow, useVueFlow } from '@vue-flow/core'
import { Background } from '@vue-flow/background'
import { Controls } from '@vue-flow/controls'
import { ElMessage } from 'element-plus'
import OpNode from './OpNode.vue'
import SourceNode from './SourceNode.vue'
import { nodes, edges, state, canvasApi, previewNodeId, nodeWindows } from '../store'
import { api } from '../api'

const {
  screenToFlowCoordinate, fitView,
  setNodes, setEdges, addNodes, addEdges, removeNodes,
  getNodes, getEdges
} = useVueFlow()

let edgeSeq = 0
const patchTimers = {}
const patchBuffers = {}
let syncTimer = null

function newNodeId() {
  let max = 0
  for (const n of getNodes.value) {
    const m = /^n(\d+)$/.exec(n.id)
    if (m) max = Math.max(max, parseInt(m[1], 10))
  }
  // 防御导入的自定义 id 与 n数字 冲突
  let id = `n${max + 1}`
  while (getNodes.value.some(n => n.id === id)) id = `n${++max + 1}`
  return id
}
function newEdgeId() { return `e${++edgeSeq}` }

/* ---------------- 节点构造 ---------------- */
function makeNode(opName, params, position, id, disabled = false) {
  const def = state.operators.find(o => o.op === opName)
  const defs = def ? def.params : []
  const p = {}
  for (const d of defs) p[d.key] = d.default
  Object.assign(p, params || {})

  const nodeId = id || newNodeId()
  const node = {
    id: nodeId,
    type: 'op',
    position,
    data: {
      op: opName,
      title: def ? def.title : opName,
      category: def ? def.category : '',
      inputCount: def && def.inputCount ? def.inputCount : 1,
      params: p,
      defs,
      ms: 0,
      disabled,
      error: false,
      outStats: null,
      onParam(patch) {
        // 必须写 store 里的响应式节点，而不是 makeNode 闭包捕获的原始 params 对象：
        // 原始对象的修改不会触发 Vue 更新，计算属性（如模板缩略图/名称）会一直是旧值，
        // 表现为「选了模板但节点仍显示未选择模板」，刷新后才恢复。
        const live = getNodes.value.find((n) => n.id === nodeId)
        Object.assign(live ? live.data.params : p, patch)
        queuePatch(nodeId, patch)
      },
      onDisable(v) {
        const live = getNodes.value.find((n) => n.id === nodeId)
        if (live) live.data.disabled = v
        else node.data.disabled = v
        scheduleSync()
      },
      onRemove() {
        removeNodes([nodeId])
        if (state.selectedId === nodeId) state.selectedId = null
        scheduleSync()
      }
    }
  }
  return node
}

function nextPosition() {
  const n = getNodes.value.length
  return { x: 80 + n * 235, y: 110 + (n % 2) * 80 }
}

/* ---------------- 数据源节点 ---------------- */
function makeSourceNode(position, id, name) {
  return {
    id: id || newNodeId(),
    type: 'source',
    position: position || { x: 60, y: 150 },
    data: { name: name || '', error: false }
  }
}

function addSourceNode(pos) {
  const ns = getNodes.value
  const heads = ns.filter(n => !getEdges.value.some(e => e.target === n.id))
  let p = pos
  if (!p) {
    if (ns.length) {
      // 现有节点整体右移，给数据源腾出链头位置。
      // 注意：不能用 setNodes 重建（会丢掉自定义 data），直接改 position 即可
      const minX = Math.min(...ns.map(n => n.position.x))
      const minY = Math.min(...ns.map(n => n.position.y))
      for (const n of ns) n.position = { x: n.position.x + 260, y: n.position.y }
      p = { x: Math.max(20, minX), y: minY }
    } else {
      p = { x: 80, y: 150 }
    }
  }
  const node = makeSourceNode(p)
  addNodes([node])
  // 已有唯一链头时自动接上，省去手动连线
  if (heads.length === 1) addEdges([{ id: newEdgeId(), source: node.id, target: heads[0].id }])
  state.selectedId = node.id
  scheduleSync()
}

function chainTail() {
  const outs = new Set(getEdges.value.map(e => e.source))
  const tails = getNodes.value.filter(n => !outs.has(n.id))
  return tails.length === 1 ? tails[0] : null
}

function addOp(opInfo, pos) {
  const tail = chainTail()
  const node = makeNode(opInfo.op, {}, pos || nextPosition())
  addNodes([node])
  // 双输入节点默认接第一路，第二路等用户挑另一条分支连上
  if (tail) {
    addEdges([{
      id: newEdgeId(), source: tail.id, target: node.id,
      targetHandle: node.data.inputCount >= 2 ? 'in0' : undefined
    }])
  }
  if (node.data.inputCount >= 2) ElMessage.info('该节点需要两路输入：另一条分支请连到下方输入口')
  state.selectedId = node.id
  scheduleSync()
}

function addTemplateNode(tpl, pos) {
  if (!state.operators.find(o => o.op === 'template_match')) {
    ElMessage.error('后端未注册 template_match 算子')
    return
  }
  const tail = chainTail()
  const node = makeNode('template_match', { asset: tpl.id }, pos || nextPosition())
  addNodes([node])
  if (tail) addEdges([{ id: newEdgeId(), source: tail.id, target: node.id }])
  state.selectedId = node.id
  scheduleSync()
}

/* ---------------- 连线校验 ---------------- */
function isValid(conn) {
  if (!conn) return false
  if (conn.source === conn.target) return false

  const target = getNodes.value.find(n => n.id === conn.target)
  const cap = (target && target.data && target.data.inputCount) || 1
  const used = getEdges.value.filter(e => e.target === conn.target)
  // 同一输入口只能一条边；双输入节点的两个口可分别接入
  const handle = conn.targetHandle || 'in0'
  if (used.some(e => (e.targetHandle || 'in0') === handle)) return false
  if (used.length >= cap) return false
  const adj = new Map()
  for (const e of getEdges.value) {
    if (!adj.has(e.source)) adj.set(e.source, [])
    adj.get(e.source).push(e.target)
  }
  const stack = [conn.target]
  const seen = new Set()
  while (stack.length) {
    const cur = stack.pop()
    if (cur === conn.source) return false
    if (seen.has(cur)) continue
    seen.add(cur)
    for (const nx of adj.get(cur) || []) stack.push(nx)
  }
  return true
}

function onConnect(conn) {
  if (!isValid(conn)) {
    ElMessage.warning('该输入口已被占用，或连线会形成环路')
    return
  }
  addEdges([{
    id: newEdgeId(),
    source: conn.source,
    target: conn.target,
    sourceHandle: conn.sourceHandle,
    targetHandle: conn.targetHandle
  }])
  scheduleSync()
}

/* ---------------- 图同步 ---------------- */
function scheduleSync() {
  if (syncTimer) clearTimeout(syncTimer)
  syncTimer = setTimeout(syncNow, 180)
}

async function syncNow() {
  const ns = getNodes.value
  const es = getEdges.value
  // 数据源节点是纯前端概念，不进后端 pipeline
  const real = ns.filter(n => n.type !== 'source')
  // 预览节点/悬浮窗对应的节点被删除后自动清理
  if (previewNodeId.value && !real.some(n => n.id === previewNodeId.value))
    previewNodeId.value = ''
  const liveIds = new Set(ns.map(n => n.id))
  nodeWindows.value = nodeWindows.value.filter(id => liveIds.has(id))
  if (!real.length) {
    // 删空画布也要通知后端清空管线（后端 compile 支持空图），
    // 否则旧管线继续推帧、且 onGraphChange 不触发导致已删节点"复活"
    try {
      previewNodeId.value = ''
      nodeWindows.value = []
      await api.put('/api/pipeline', { nodes: [], edges: [], previewNode: '' })
      if (canvasApi.onGraphChange) canvasApi.onGraphChange()
    } catch (err) {
      ElMessage.error(err.message)
    }
    return
  }
  const ids = new Set(real.map(n => n.id))
  const graph = {
    nodes: real.map(n => ({
      id: n.id,
      op: n.data.op,
      params: n.data.params,
      disabled: !!n.data.disabled
    })),
    edges: es.filter(e => ids.has(e.source) && ids.has(e.target))
            .map(e => ({ source: e.source, target: e.target,
                         sourceHandle: e.sourceHandle || 'out',
                         targetHandle: e.targetHandle || 'in0' })),
    previewNode: previewNodeId.value || ''
  }
  try {
    await api.put('/api/pipeline', graph)
    for (const n of ns) n.data.error = false
    if (canvasApi.onGraphChange) canvasApi.onGraphChange()
  } catch (err) {
    ElMessage.error(err.message)
    const m = /节点[\s:：]+([A-Za-z0-9_]+)/.exec(err.message)
    if (m) {
      const bad = ns.find(n => n.id === m[1])
      if (bad) bad.data.error = true
    }
  }
}

function queuePatch(id, patch) {
  patchBuffers[id] = Object.assign(patchBuffers[id] || {}, patch)
  if (patchTimers[id]) clearTimeout(patchTimers[id])
  patchTimers[id] = setTimeout(async () => {
    const body = patchBuffers[id]
    patchBuffers[id] = {}
    try {
      await api.patch('/api/pipeline/params', { nodeId: id, params: body })
      if (canvasApi.onGraphChange) canvasApi.onGraphChange()
    } catch (err) {
      ElMessage.error(err.message)
      // 发送前已清空缓冲，失败时回填避免这批参数修改永久丢失
      patchBuffers[id] = Object.assign(patchBuffers[id] || {}, body)
      const n = getNodes.value.find(x => x.id === id)
      if (n) n.data.error = true
    }
  }, 70)
}

/* ---------------- 交互 ---------------- */
function onDrop(e) {
  e.preventDefault()
  if (state.locked) return   // 默认演示方案只读
  const pos = screenToFlowCoordinate({ x: e.clientX, y: e.clientY })
  if (e.dataTransfer.getData('application/x-source')) {
    addSourceNode(pos)
    return
  }
  const opName = e.dataTransfer.getData('application/x-op')
  const tplRaw = e.dataTransfer.getData('application/x-template')
  if (opName) {
    const def = state.operators.find(o => o.op === opName)
    if (def) addOp(def, pos)
    return
  }
  if (tplRaw) {
    try { addTemplateNode(JSON.parse(tplRaw), pos) } catch (err) { /* ignore */ }
  }
}

function onNodesChange(changes) {
  const arr = Array.isArray(changes) ? changes : [changes]
  let changed = false
  if (arr.some(c => c && c.type === 'remove')) {
    if (state.selectedId && !getNodes.value.find(n => n.id === state.selectedId)) {
      state.selectedId = null
    }
    changed = true
  }
  // 拖拽结束（dragging=false 的 position change）也要同步，
  // 否则布局改动永不保存，刷新后回到旧坐标
  if (arr.some(c => c && c.type === 'position' && c.dragging === false)) changed = true
  if (changed) scheduleSync()
}

function onEdgesChange(changes) {
  const arr = Array.isArray(changes) ? changes : [changes]
  if (arr.some(c => c && c.type === 'remove')) scheduleSync()
}

function onNodeClick({ node }) { state.selectedId = node.id }
function onPaneClick() { state.selectedId = null }

/* ---------------- 统计回填 ---------------- */
watch(() => state.stats, (s) => {
  if (!s || !s.nodes) return
  for (const sn of s.nodes) {
    const n = getNodes.value.find(x => x.id === sn.id)
    if (n) {
      n.data.ms = sn.ms || 0
      n.data.outStats = sn.stats || null
    }
  }
})

/* ---------------- 对外 API ---------------- */
// 旧方案兼容：原 feature_match 是 SIFT 局部特征匹配；新版 feature_match
// 改为 VM 风格边缘特征匹配，旧参数迁移到独立节点 sift_match。
function migrateGraph(graph) {
  if (!graph || !Array.isArray(graph.nodes)) return graph
  const nodes = graph.nodes.map(n => {
    if (!n || n.op !== 'feature_match') return n
    const p = n.params || {}
    const legacySift = p.features !== undefined || p.ratio !== undefined ||
      p.minInliers !== undefined
    return legacySift ? { ...n, op: 'sift_match' } : n
  })
  return { ...graph, nodes }
}

function loadGraph(sourceGraph) {
  const graph = migrateGraph(sourceGraph)
  const defs = state.operators || []
  const list = (graph.nodes || []).map((n, i) => {
    const position = n.position || { x: 70 + i * 230, y: 100 + (i % 2) * 90 }
    if (n.type === 'source') return makeSourceNode(position, n.id, n.name)
    const def = defs.find(o => o.op === n.op)
    return makeNode(n.op, n.params, position, n.id, !!n.disabled)
  })
  const edgeList = (graph.edges || []).map((e) => ({
    id: newEdgeId(),
    source: e.source,
    target: e.target,
    sourceHandle: e.sourceHandle || 'out',
    targetHandle: e.targetHandle || 'in0',
    type: e.type || 'default'   // 贝塞尔曲线（Vue Flow 注册名为 'default'）
  }))
  const pv = graph.previewNode || ''
  previewNodeId.value = (pv && list.some(n => n.id === pv && n.type !== 'source')) ? pv : ''
  nodeWindows.value = []

  // 一次性替换整张图：直接写 v-model 源 ref（setEdges 中转会被 onEdgesChange
  // 的旧边列表回写覆盖，导致多条边只留一条，实测必现）
  nodes.value = list
  edges.value = []
  nextTick(() => {
    edges.value = edgeList
  })
  nextTick(() => {
    setTimeout(() => {
      // 兜底：若仍有边被回写覆盖，用 setEdges 强制对齐一次
      if (getEdges.value.length !== edgeList.length) setEdges(edgeList)
      try { fitView({ padding: 0.25 }) } catch (e) {}
    }, 80)
    setTimeout(syncNow, 300)
  })
}

onBeforeUnmount(() => {
  if (syncTimer) clearTimeout(syncTimer)
  for (const t of Object.values(patchTimers)) clearTimeout(t)
})

onMounted(() => {
  canvasApi.addNode = (def) => addOp(def)
  canvasApi.addTemplateNode = (tpl) => addTemplateNode(tpl)
  canvasApi.addSourceNode = () => addSourceNode()
  canvasApi.loadGraph = loadGraph
  canvasApi.toGraph = () => ({
    nodes: getNodes.value.map(n => n.type === 'source'
      ? { id: n.id, type: 'source', name: n.data.name, position: n.position }
      : { id: n.id, op: n.data.op, params: n.data.params, disabled: !!n.data.disabled, position: n.position }),
    edges: getEdges.value.map(e => ({ source: e.source, target: e.target,
                                       sourceHandle: e.sourceHandle || 'out',
                                       targetHandle: e.targetHandle || 'in0',
                                       type: e.type || 'default' })),
    previewNode: previewNodeId.value || ''
  })
  canvasApi.removeNode = (id) => { removeNodes([id]); scheduleSync() }
  canvasApi.fit = () => fitView({ padding: 0.25 })
  // 主动把当前画布同步到后端（加载方案/默认方案后调用，后端管线与画布保持一致）
  canvasApi.syncNow = syncNow

  // 调试/自动化入口
  window.__vn = { nodes: getNodes, edges: getEdges, api: canvasApi, addSource: addSourceNode }
})
</script>

<template>
  <div class="canvas-wrap" @dragover.prevent @drop="onDrop">
    <VueFlow
      v-model:nodes="nodes"
      v-model:edges="edges"
      :default-viewport="{ zoom: 0.9 }"
      :min-zoom="0.2"
      :max-zoom="2"
      :delete-key-code="(state.locked || state.editingRoi || state.cropping) ? null : ['Delete', 'Backspace']"
      :nodes-draggable="!state.locked"
      :nodes-connectable="!state.locked"
      :edges-updatable="!state.locked"
      :is-valid-connection="isValid"
      :default-edge-options="{ type: 'default' }"
      @connect="onConnect"
      @nodes-change="onNodesChange"
      @edges-change="onEdgesChange"
      @node-click="onNodeClick"
      @pane-click="onPaneClick"
    >
      <Background :gap="18" :size="1" pattern-color="#1c2532" />
      <Controls :show-interactive="false" position="bottom-left" />
      <template #node-op="nodeProps">
        <OpNode v-bind="nodeProps" />
      </template>
      <template #node-source="nodeProps">
        <SourceNode v-bind="nodeProps" />
      </template>
    </VueFlow>
    <div v-if="!nodes.length" class="canvas-empty">从左侧拖入数据源与算子，双击算子可快速添加</div>
  </div>
</template>
