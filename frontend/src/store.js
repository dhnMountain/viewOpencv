import { reactive, ref } from 'vue'
import { api } from './api'

export const nodes = ref([])
export const edges = ref([])
// 结果预览输出节点：空 = 管线终点；否则预览该中间节点的输出（不影响下游执行）
export const previewNodeId = ref('')

export const state = reactive({
  operators: [],
  templates: [],
  sources: [],
  stats: null,
  source: { type: 'none' },
  selectedId: null,
  connected: false,
  cropping: false,
  cropMode: '',       // template-rect / roi-rect / roi-circle / roi-polygon
  cropNodeId: '',     // 非空 = 框选结果写回该节点的搜索 ROI，而不是创建模板
  editingRoi: false,  // 搜索区图形编辑模式（选中/移动/顶点/删除）
  roiSelected: -1,    // 当前选中的 roiShapes 下标
  locked: false,          // 默认演示方案模式：画布只读，禁止改节点
  previewRequest: 0   // 自增即请求展开右侧预览面板
})

// 每个节点可弹出独立悬浮窗实时查看输出（仅前端会话状态，不写方案）
export const nodeWindows = ref([])

export function isNodeWindowOpen(id) {
  return nodeWindows.value.includes(id)
}

export function toggleNodeWindow(id) {
  const i = nodeWindows.value.indexOf(id)
  if (i >= 0) nodeWindows.value.splice(i, 1)
  else nodeWindows.value.push(id)
}

export function closeNodeWindow(id) {
  const i = nodeWindows.value.indexOf(id)
  if (i >= 0) nodeWindows.value.splice(i, 1)
}

export const canvasApi = {
  addNode: null,
  addTemplateNode: null,
  removeNode: null,
  loadGraph: null,
  toGraph: null,
  fit: null,
  onGraphChange: null   // 画布变化（同步到后端成功）后的回调，用于自动保存方案
}

export async function refreshTemplates() {
  state.templates = await api.get('/api/templates')
}

export async function refreshSources() {
  state.sources = await api.get('/api/sources')
}

export function selectedNode() {
  return nodes.value.find(n => n.id === state.selectedId) || null
}
