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
  cropping: false
})

export const canvasApi = {
  addNode: null,
  addTemplateNode: null,
  removeNode: null,
  loadGraph: null,
  toGraph: null,
  fit: null
}

export async function refreshTemplates() {
  state.templates = await api.get('/api/templates')
}

export function selectedNode() {
  return nodes.value.find(n => n.id === state.selectedId) || null
}
