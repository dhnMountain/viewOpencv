import { reactive, ref } from 'vue'
import { api } from './api'

export const nodes = ref([])
export const edges = ref([])

export const state = reactive({
  operators: [],
  templates: [],
  stats: null,
  source: { type: 'none' },
  selectedId: null,
  connected: false,
  cropping: false,
  locked: false,          // 默认演示方案模式：画布只读，禁止改节点
  previewRequest: 0   // 自增即请求展开右侧预览面板
})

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

export function selectedNode() {
  return nodes.value.find(n => n.id === state.selectedId) || null
}
