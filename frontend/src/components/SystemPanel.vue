<script setup>
import { computed, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'
import {
  Setting, Close, Check, Refresh, VideoPlay, Download, Cpu, Monitor, DataAnalysis
} from '@element-plus/icons-vue'
import { api } from '../api'

const props = defineProps({ modelValue: { type: Boolean, default: false } })
const emit = defineEmits(['update:modelValue'])

const visible = computed({
  get: () => props.modelValue,
  set: (v) => emit('update:modelValue', v)
})

const tab = ref('perf')
const info = ref(null)
const settings = ref({ threads: 0, opencl: false, ipp: true, ippNotExact: true, optimized: true })
const loading = ref(false)
const saving = ref(false)
const bench = ref(null)
const benching = ref(false)
const diag = ref(null)
const diagLoading = ref(false)
const err = ref('')

const maxThreads = computed(() => Math.max(8, (info.value && info.value.cpu.count) || 8))

const openclHint = computed(() => {
  if (!info.value) return ''
  const o = info.value.opencl
  if (!o.have) return '当前构建未检测到 OpenCL 设备'
  const dev = (o.devices || [])[0]
  return dev ? `检测到 ${dev.name}（${dev.type}）` : '已检测到 OpenCL 运行时'
})

const supportedFeatures = computed(() =>
  ((info.value && info.value.cpu.features) || []).filter((f) => f.supported)
)
const unsupportedFeatures = computed(() =>
  ((info.value && info.value.cpu.features) || []).filter((f) => !f.supported)
)

const benchRows = computed(() => {
  if (!bench.value) return []
  const rows = bench.value.rows || []
  const base = rows.length ? rows[0].ms : 1
  return rows.map((r) => ({
    ...r,
    speedup: base > 0 ? base / r.ms : 1
  }))
})

const diagRows = computed(() => {
  const p = (diag.value && diag.value.probe) || {}
  const rows = []
  for (const [k, v] of Object.entries(p)) {
    if (k === 'error') continue
    rows.push({ name: k, ok: !!v.ok, detail: v.ok ? String(v.value ?? v.status ?? '') : (v.error || '') })
  }
  return rows
})

async function loadInfo() {
  loading.value = true
  err.value = ''
  try {
    info.value = await api.get('/api/system/info')
    settings.value = { ...info.value.settings }
  } catch (e) {
    err.value = e.message
  } finally {
    loading.value = false
  }
}

async function save() {
  saving.value = true
  try {
    const r = await api.put('/api/system/settings', settings.value)
    settings.value = { ...r.settings }
    ElMessage.success('设置已应用，并会随重启保留')
    await loadInfo()
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    saving.value = false
  }
}

async function reload() {
  await loadInfo()
  ElMessage.info('已恢复为当前生效的设置')
}

async function runBench() {
  benching.value = true
  try {
    bench.value = await api.post('/api/system/benchmark', { iterations: 5 })
  } catch (e) {
    ElMessage.error('基准失败：' + e.message)
  } finally {
    benching.value = false
  }
}

async function loadDiag() {
  diagLoading.value = true
  try {
    diag.value = await api.get('/api/system/diagnostics')
  } catch (e) {
    ElMessage.error('诊断失败：' + e.message)
  } finally {
    diagLoading.value = false
  }
}

function exportDiag() {
  if (!diag.value) return
  const blob = new Blob([JSON.stringify(diag.value, null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `vision-node-diagnostics-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '')}.json`
  a.click()
  URL.revokeObjectURL(a.href)
}

watch(visible, (v) => {
  if (v && !info.value) loadInfo()
})
watch(tab, (v) => {
  if (v === 'diag' && !diag.value) loadDiag()
})
</script>

<template>
  <el-drawer v-model="visible" size="620px" :with-header="false" class="sys-drawer" direction="rtl">
    <div class="sys-hd">
      <el-icon class="sys-hd-ico"><Setting /></el-icon>
      <span class="sys-hd-t">系统设置</span>
      <span class="sys-hd-sub" v-if="info">OpenCV {{ info.version.string }}</span>
      <span style="flex:1"></span>
      <el-button text :icon="Close" size="small" @click="visible = false" />
    </div>

    <div v-if="err" class="sys-err">{{ err }}</div>

    <el-tabs v-model="tab" class="sys-tabs">
      <!-- ---------------- 性能 ---------------- -->
      <el-tab-pane name="perf">
        <template #label><el-icon><Cpu /></el-icon><span style="margin-left:4px">性能</span></template>

        <div class="sys-sec">
          <div class="sys-label">线程数</div>
          <div class="sys-slider">
            <el-slider
              v-model="settings.threads"
              :min="0"
              :max="maxThreads"
              :step="1"
            />
            <el-input-number
              v-model="settings.threads"
              :min="0"
              :max="maxThreads"
              :step="1"
              size="small"
              controls-position="right"
              class="sys-num"
            />
            <span class="sys-auto" v-if="settings.threads === 0">自动</span>
          </div>
          <div class="sys-hint">
            0 = 自动使用全部 {{ info ? info.cpu.count : '—' }} 个逻辑核。
            限制后可避免与相机采集线程抢 CPU（大图视频流场景常见）。
          </div>
        </div>

        <div class="sys-sec">
          <div class="sys-switch">
            <div>
              <div class="sys-label">硬件加速（OpenCL）</div>
              <div class="sys-hint">{{ openclHint }}</div>
            </div>
            <el-switch v-model="settings.opencl" :disabled="!info || !info.opencl.have" />
          </div>
          <div class="sys-hint sys-warn" v-if="settings.opencl">
            首次启用会有 1–2 秒 kernel 编译开销；轮廓匹配的顶层粗搜会交给 GPU，
            目标数/角度范围较大时提速明显，精修仍由 CPU 多线程完成。
          </div>
        </div>

        <div class="sys-sec">
          <div class="sys-switch">
            <div>
              <div class="sys-label">Intel IPP 加速</div>
              <div class="sys-hint">{{ info ? info.ipp.version || '当前构建未启用 IPP' : '—' }}</div>
            </div>
            <el-switch v-model="settings.ipp" />
          </div>
          <div class="sys-switch" style="margin-top:10px">
            <div>
              <div class="sys-label">允许近似算法（IPP Not-Exact）</div>
              <div class="sys-hint">精度差异在 1 LSB 内，换取更快速度</div>
            </div>
            <el-switch v-model="settings.ippNotExact" :disabled="!settings.ipp" />
          </div>
          <div class="sys-switch" style="margin-top:10px">
            <div>
              <div class="sys-label">SIMD 优化路径</div>
              <div class="sys-hint">关闭后强制走通用实现，仅在排查精度问题时需要</div>
            </div>
            <el-switch v-model="settings.optimized" />
          </div>
        </div>

        <div class="sys-actions">
          <el-button type="primary" :icon="Check" :loading="saving" @click="save">应用设置</el-button>
          <el-button :icon="Refresh" @click="reload">恢复当前值</el-button>
        </div>

        <div class="sys-block">
          <div class="sys-block-hd">
            <span>性能基准</span>
            <el-button size="small" :icon="VideoPlay" :loading="benching" @click="runBench">运行</el-button>
          </div>
          <div class="sys-hint">
            对 1280×1024 灰度图跑 {{ bench ? bench.iterations : 5 }} 次高斯模糊（21×21），
            用于验证线程数设置是否真的生效。
          </div>
          <el-table v-if="benchRows.length" :data="benchRows" size="small" class="sys-table">
            <el-table-column prop="label" label="线程" width="76" />
            <el-table-column label="耗时" width="110">
              <template #default="{ row }">{{ row.ms.toFixed(2) }} ms</template>
            </el-table-column>
            <el-table-column label="加速比">
              <template #default="{ row }">×{{ row.speedup.toFixed(2) }}</template>
            </el-table-column>
          </el-table>
        </div>
      </el-tab-pane>

      <!-- ---------------- 关于 ---------------- -->
      <el-tab-pane name="about">
        <template #label><el-icon><Monitor /></el-icon><span style="margin-left:4px">关于</span></template>

        <div v-if="info" class="sys-about">
          <div class="sys-kv"><span>OpenCV</span><b>{{ info.version.string }}</b></div>
          <div class="sys-kv"><span>版本号</span><b>{{ info.version.major }}.{{ info.version.minor }}.{{ info.version.revision }}</b></div>
          <div class="sys-kv"><span>算法提示</span><b>{{ info.algorithmHint }}</b></div>
          <div class="sys-kv"><span>逻辑核心</span><b>{{ info.cpu.count }}</b></div>
          <div class="sys-kv"><span>IPP</span><b>{{ info.ipp.version || '未启用' }}</b></div>
          <div class="sys-kv"><span>缓存目录</span><b class="dim mono">{{ info.paths.cacheDirectory }}</b></div>
        </div>

        <div class="sys-sub-t">已启用的 CPU 指令集</div>
        <div class="sys-tags">
          <el-tag
            v-for="f in supportedFeatures"
            :key="f.id"
            type="success"
            size="small"
            effect="dark"
          >{{ f.name }}</el-tag>
          <span v-if="!supportedFeatures.length" class="sys-hint">未检测到</span>
        </div>
        <el-collapse class="sys-collapse" v-if="unsupportedFeatures.length">
          <el-collapse-item :title="`未启用 / 不适用（${unsupportedFeatures.length}）`" name="off">
            <div class="sys-tags">
              <el-tag
                v-for="f in unsupportedFeatures"
                :key="f.id"
                type="info"
                size="small"
                effect="plain"
              >{{ f.name }}</el-tag>
            </div>
          </el-collapse-item>
        </el-collapse>

        <div class="sys-sub-t">构建信息</div>
        <el-collapse class="sys-collapse">
          <el-collapse-item title="展开完整构建配置" name="build">
            <pre class="sys-pre">{{ info ? info.build : '' }}</pre>
          </el-collapse-item>
        </el-collapse>
      </el-tab-pane>

      <!-- ---------------- 诊断 ---------------- -->
      <el-tab-pane name="diag">
        <template #label><el-icon><DataAnalysis /></el-icon><span style="margin-left:4px">诊断</span></template>

        <div class="sys-block-hd">
          <span class="sys-sub-t" style="margin:0">能力探针</span>
          <div>
            <el-button size="small" :icon="Refresh" :loading="diagLoading" @click="loadDiag">刷新</el-button>
            <el-button size="small" :icon="Download" :disabled="!diag" @click="exportDiag">导出 JSON</el-button>
          </div>
        </div>
        <div class="sys-hint">
          这些函数没有画布语义（矩阵运算、运行时开关），不做成节点；
          这里验证它们在当前环境是否可调用，排查「为什么某算子跑不起来」时最有用。
        </div>

        <el-table v-if="diagRows.length" :data="diagRows" size="small" class="sys-table">
          <el-table-column prop="name" label="探针" width="220" />
          <el-table-column label="状态" width="80">
            <template #default="{ row }">
              <el-tag :type="row.ok ? 'success' : 'danger'" size="small" effect="dark">
                {{ row.ok ? '可用' : '失败' }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column prop="detail" label="结果" show-overflow-tooltip />
        </el-table>

        <div class="sys-sub-t">数组导出（bindings_utils）</div>
        <el-collapse class="sys-collapse" v-if="diag">
          <el-collapse-item
            v-for="(v, k) in diag.dump"
            :key="k"
            :title="`${k} · ${v.ok ? 'ok' : '失败'}`"
            :name="k"
          >
            <pre class="sys-pre">{{ v.ok ? v.value : v.error }}</pre>
          </el-collapse-item>
        </el-collapse>
        <div v-else class="sys-hint">打开本页时自动加载…</div>
      </el-tab-pane>
    </el-tabs>
  </el-drawer>
</template>
