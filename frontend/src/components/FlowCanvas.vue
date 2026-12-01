<script setup>
import { onMounted, watch, nextTick } from 'vue'
import { VueFlow, useVueFlow } from '@vue-flow/core'
import { Background } from '@vue-flow/background'
import { Controls } from '@vue-flow/controls'
import { ElMessage } from 'element-plus'
import OpNode from './OpNode.vue'
import { nodes, edges, state, canvasApi } from '../store'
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
  return `n${max + 1}`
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
      params: p,
      defs,
      ms: 0,
      disabled,
      error: false,
      outStats: null,
      onParam(patch) {
        Object.assign(p, patch)
        queuePatch(nodeId, patch)
      },
      onDisable(v) {
        node.data.disabled = v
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

function chainTail() {
  const outs = new Set(getEdges.value.map(e => e.source))
  const tails = getNodes.value.filter(n => !outs.has(n.id))
  return tails.length === 1 ? tails[0] : null
}

function addOp(opInfo, pos) {
  const tail = chainTail()
  const node = makeNode(opInfo.op, {}, pos || nextPosition())
  addNodes([node])
  if (tail) addEdges([{ id: newEdgeId(), source: tail.id, target: node.id }])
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
  if (getEdges.value.some(e => e.target === conn.target)) return false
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
    ElMessage.warning('该连接会造成分叉、合流或成环（v1 仅支持单链）')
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
  if (!ns.length) return
  const graph = {
    nodes: ns.map(n => ({
      id: n.id,
      op: n.data.op,
      params: n.data.params,
      disabled: !!n.data.disabled
    })),
    edges: es.map(e => ({ source: e.source, target: e.target }))
  }
  try {
    await api.put('/api/pipeline', graph)
    for (const n of ns) n.data.error = false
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
    } catch (err) {
      ElMessage.error(err.message)
      const n = getNodes.value.find(x => x.id === id)
      if (n) n.data.error = true
    }
  }, 70)
}

/* ---------------- 交互 ---------------- */
function onDrop(e) {
  e.preventDefault()
  const pos = screenToFlowCoordinate({ x: e.clientX, y: e.clientY })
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
  if (arr.some(c => c && c.type === 'remove')) {
    if (state.selectedId && !getNodes.value.find(n => n.id === state.selectedId)) {
      state.selectedId = null
    }
    scheduleSync()
  }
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
function loadGraph(graph) {
  const defs = state.operators || []
  const list = (graph.nodes || []).map((n, i) => {
    const def = defs.find(o => o.op === n.op)
    const position = n.position || { x: 70 + i * 230, y: 100 + (i % 2) * 90 }
    return makeNode(n.op, n.params, position, n.id, !!n.disabled)
  })
  const edgeList = (graph.edges || []).map((e) => ({
    id: newEdgeId(),
    source: e.source,
    target: e.target
  }))

  setNodes(list)
  // 等节点进入 store 后再灌边，否则边会被丢弃
  nextTick(() => {
    setEdges(edgeList)
    setTimeout(() => { try { fitView({ padding: 0.25 }) } catch (e) {} }, 60)
    setTimeout(syncNow, 260)
  })
}

onMounted(() => {
  canvasApi.addNode = (def) => addOp(def)
  canvasApi.addTemplateNode = (tpl) => addTemplateNode(tpl)
  canvasApi.loadGraph = loadGraph
  canvasApi.toGraph = () => ({
    nodes: getNodes.value.map(n => ({ id: n.id, op: n.data.op, params: n.data.params, disabled: !!n.data.disabled })),
    edges: getEdges.value.map(e => ({ source: e.source, target: e.target }))
  })
  canvasApi.removeNode = (id) => { removeNodes([id]); scheduleSync() }
  canvasApi.fit = () => fitView({ padding: 0.25 })

  window.__vn = { nodes: getNodes, edges: getEdges }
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
      :delete-key-code="['Delete', 'Backspace']"
      :is-valid-connection="isValid"
      :default-edge-options="{ type: 'smoothstep' }"
      @connect="onConnect"
      @nodes-change="onNodesChange"
      @edges-change="onEdgesChange"
      @node-click="onNodeClick"
      @pane-click="onPaneClick"
    >
      <Background :gap="18" :size="1" pattern-color="#242936" />
      <Controls :show-interactive="false" position="bottom-left" />
      <template #node-op="nodeProps">
        <OpNode v-bind="nodeProps" />
      </template>
    </VueFlow>
    <div v-if="!nodes.length" class="canvas-empty">从左侧拖入算子，或双击算子快速添加</div>
  </div>
</template>
