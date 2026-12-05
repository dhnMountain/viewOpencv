<script setup>
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import {
  Tools, Refresh, Check, Close, Warning, FolderOpened, Setting,
  Monitor, Cpu, Download, VideoPlay, Loading, Minus, FullScreen,
  Document, InfoFilled, CircleCheck, CircleClose
} from '@element-plus/icons-vue'

const setup = window.vnSetup || {}
const win = window.vnWin || {}

const detecting = ref(false)
const report = ref(null)
const config = ref({ opencvDir: '', boostRoot: '' })
const saving = ref(false)
const building = ref('')
const logs = ref([])
const logBox = ref(null)

const okCount = computed(() =>
  (report.value?.items || []).filter((i) => i.ok).length)
const totalCount = computed(() => (report.value?.items || []).length)
const allCoreOk = computed(() => {
  if (!report.value) return false
  const core = ['cmake', 'msvc', 'opencv', 'opencvDll', 'boost', 'node', 'npm', 'electron']
  return (report.value.items || []).filter((i) => core.includes(i.key)).every((i) => i.ok)
})
const readyToLaunch = computed(() =>
  (report.value?.items || []).filter((i) => i.key === 'backend' || i.key === 'frontend').every((i) => i.ok))

function iconFor(item) {
  if (item.ok) return CircleCheck
  return CircleClose
}
function statusType(item) { return item.ok ? 'success' : 'danger' }

async function detect() {
  detecting.value = true
  try {
    report.value = await setup.detect()
    config.value = { ...report.value.config }
  } catch (e) {
    ElMessage.error(`检测失败：${e.message || e}`)
  } finally {
    detecting.value = false
  }
}

async function pickDir(field) {
  try {
    const dir = await setup.pickDirectory()
    if (dir) config.value[field] = dir.replace(/\\/g, '/')
  } catch (e) { /* 用户取消 */ }
}

async function save() {
  saving.value = true
  try {
    // config.value 是 Vue 响应式 Proxy，Electron IPC 用结构化克隆传参，
    // Proxy 无法被克隆（报 "An object could not be cloned"），必须先展开成普通对象
    const res = await setup.saveConfig({ ...config.value })
    if (!res.ok) throw new Error(res.error)
    ElMessage.success('配置已保存到 data/build-env.json，构建时会自动读取')
    await detect()
  } catch (e) {
    ElMessage.error(`保存失败：${e.message || e}`)
  } finally {
    saving.value = false
  }
}

function pushLog(payload) {
  logs.value.push(payload)
  if (logs.value.length > 400) logs.value.shift()
  requestAnimationFrame(() => {
    if (logBox.value) logBox.value.scrollTop = logBox.value.scrollHeight
  })
}

async function buildBackend() {
  if (!allCoreOk.value) {
    ElMessage.warning('核心依赖未就绪，请先安装缺失项并重新检测')
    return
  }
  logs.value = []
  building.value = 'backend'
  try {
    const res = await setup.buildBackend()
    if (!res.ok) { ElMessage.error(res.error); building.value = '' }
  } catch (e) { ElMessage.error(String(e)); building.value = '' }
}

async function buildFrontend() {
  logs.value = []
  building.value = 'frontend'
  try {
    const res = await setup.buildFrontend()
    if (!res.ok) { ElMessage.error(res.error); building.value = '' }
  } catch (e) { ElMessage.error(String(e)); building.value = '' }
}

async function cancelBuild() {
  await setup.cancelBuild()
}

async function launchApp() {
  if (!readyToLaunch.value) {
    ElMessage.warning('请先构建后端与前端')
    return
  }
  await setup.launchApp()
}

function onMountedHooks() {
  setup.onLog?.((p) => pushLog(p))
  setup.onBuildDone?.((p) => {
    // 完成提示统一用英文，日志末尾也补一行，方便截图/核对
    const target = building.value
    building.value = ''
    if (p.ok) {
      const label = target === 'frontend' ? 'Frontend' : 'Backend'
      pushLog({ line: `${label} build complete`, stream: 'cmd' })
      ElMessage.success(`${label} build complete`)
    } else {
      ElMessage.error(`构建失败（阶段 ${p.stage}，退出码 ${p.code}）`)
    }
    detect()
  })
  detect()
}

onMounted(onMountedHooks)
</script>

<template>
  <div class="setup-root">
    <!-- 自绘标题栏 -->
    <div class="setup-titlebar">
      <div class="setup-brand">
        <el-icon :size="16"><Setting /></el-icon>
        <span>环境配置 · Vision Node</span>
      </div>
      <div class="setup-wbtns">
        <button class="wbtn" @click="win.minimize?.()"><el-icon><Minus /></el-icon></button>
        <button class="wbtn" @click="win.toggleMax?.()"><el-icon><FullScreen /></el-icon></button>
        <button class="wbtn wbtn-close" @click="win.close?.()"><el-icon><Close /></el-icon></button>
      </div>
    </div>

    <div class="setup-body">
      <!-- 顶部状态条 -->
      <div class="setup-summary">
        <div class="sum-left">
          <el-icon :size="18" :style="{ color: allCoreOk ? 'var(--el-color-success)' : 'var(--el-color-warning)' }">
            <component :is="allCoreOk ? CircleCheck : Warning" />
          </el-icon>
          <div>
            <div class="sum-title">{{ allCoreOk ? '核心依赖就绪' : '存在缺失依赖' }}</div>
            <div class="sum-sub">已检测 {{ okCount }} / {{ totalCount }} 项 · 配置窗口独立于后端运行</div>
          </div>
        </div>
        <div class="sum-actions">
          <el-button :icon="Refresh" :loading="detecting" @click="detect">重新检测</el-button>
          <el-button type="primary" :icon="VideoPlay" :disabled="!readyToLaunch || !!building" @click="launchApp">
            启动应用
          </el-button>
        </div>
      </div>

      <div class="setup-grid">
        <!-- 左：依赖检测 -->
        <section class="setup-card">
          <div class="card-hd">
            <span><el-icon><Monitor /></el-icon> 依赖检测</span>
            <el-tag size="small" :type="allCoreOk ? 'success' : 'warning'" effect="dark">
              {{ okCount }} / {{ totalCount }}
            </el-tag>
          </div>
          <div class="dep-list" v-if="report">
            <div v-for="item in report.items" :key="item.key" class="dep-row" :class="{ 'dep-bad': !item.ok }">
              <el-icon :size="16" :style="{ color: item.ok ? 'var(--el-color-success)' : 'var(--el-color-danger)' }">
                <component :is="iconFor(item)" />
              </el-icon>
              <div class="dep-info">
                <div class="dep-name">{{ item.name }}</div>
                <div class="dep-detail mono">{{ item.detail }}</div>
                <div v-if="!item.ok" class="dep-hint">{{ item.hint }}</div>
              </div>
            </div>
          </div>
          <div v-else class="empty-hint"><el-icon><Loading /></el-icon> 正在检测…</div>
        </section>

        <!-- 右：路径配置 + 构建 -->
        <div class="setup-right">
          <section class="setup-card">
            <div class="card-hd"><span><el-icon><FolderOpened /></el-icon> 编译路径配置</span></div>
            <div class="cfg-form">
              <div class="cfg-field">
                <label>OpenCV_DIR</label>
                <div class="cfg-input-row">
                  <el-input v-model="config.opencvDir" placeholder="包含 OpenCVConfig.cmake 的 build 目录" />
                  <el-button :icon="FolderOpened" @click="pickDir('opencvDir')" />
                </div>
                <div class="cfg-hint">优先级：命令行 -D &gt; 此处配置 &gt; 环境变量 &gt; 默认 D:/opencv/build</div>
              </div>
              <div class="cfg-field">
                <label>BOOST_ROOT</label>
                <div class="cfg-input-row">
                  <el-input v-model="config.boostRoot" placeholder="包含 boost/beast.hpp 的根目录" />
                  <el-button :icon="FolderOpened" @click="pickDir('boostRoot')" />
                </div>
                <div class="cfg-hint">仅使用 header-only 的 Beast，无需编译 Boost</div>
              </div>
              <div class="cfg-actions">
                <el-button type="primary" :icon="Check" :loading="saving" @click="save">保存配置</el-button>
              </div>
            </div>
          </section>

          <section class="setup-card setup-build-card">
            <div class="card-hd"><span><el-icon><Tools /></el-icon> 构建</span></div>
            <div class="build-actions">
              <el-button :icon="Cpu" :loading="building === 'backend'" :disabled="!!building" @click="buildBackend">
                构建后端
              </el-button>
              <el-button :icon="Document" :loading="building === 'frontend'" :disabled="!!building" @click="buildFrontend">
                构建前端
              </el-button>
              <el-button :icon="Close" :disabled="!building" @click="cancelBuild">取消</el-button>
            </div>
            <div ref="logBox" class="log-box mono">
              <div v-if="!logs.length" class="log-empty">构建日志会显示在这里…</div>
              <div v-for="(l, i) in logs" :key="i" class="log-line" :class="'log-' + l.stream">{{ l.line }}</div>
            </div>
          </section>
        </div>
      </div>

      <div class="setup-foot">
        <el-icon :size="13"><InfoFilled /></el-icon>
        <span>本项目仅支持 Windows。配置文件保存在 <code>data/build-env.json</code>，不会提交到仓库。</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.setup-root { height: 100%; display: flex; flex-direction: column; background: #101218; }
.setup-titlebar {
  height: 36px; flex: none; display: flex; align-items: center; justify-content: space-between;
  padding: 0 4px 0 12px; background: #171a21; border-bottom: 1px solid #2e3440;
  -webkit-app-region: drag; user-select: none;
}
.setup-brand { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #c6cddb; }
.setup-wbtns { display: flex; -webkit-app-region: no-drag; }
.wbtn {
  width: 32px; height: 30px; border: 0; background: transparent; color: #c6cddb;
  display: flex; align-items: center; justify-content: center; cursor: pointer; font-size: 13px;
}
.wbtn:hover { background: #262b36; }
.wbtn-close:hover { background: #c42b1c; color: #fff; }

.setup-body { flex: 1; min-height: 0; display: flex; flex-direction: column; padding: 14px; gap: 12px; overflow: hidden; }
.setup-summary {
  flex: none; display: flex; align-items: center; justify-content: space-between;
  padding: 12px 16px; background: #1c202a; border: 1px solid #2e3440; border-radius: 8px;
}
.sum-left { display: flex; align-items: center; gap: 12px; }
.sum-title { font-size: 14px; font-weight: 500; color: #e8eaf0; }
.sum-sub { font-size: 11px; color: #8b93a3; margin-top: 2px; }
.sum-actions { display: flex; gap: 8px; }

.setup-grid { flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.setup-right { display: flex; flex-direction: column; gap: 12px; min-height: 0; }
.setup-card {
  background: #1c202a; border: 1px solid #2e3440; border-radius: 8px;
  display: flex; flex-direction: column; min-height: 0; overflow: hidden;
}
.card-hd {
  flex: none; display: flex; align-items: center; justify-content: space-between;
  padding: 10px 14px; border-bottom: 1px solid #262b36; font-size: 13px; font-weight: 500; color: #e8eaf0;
}
.card-hd span { display: flex; align-items: center; gap: 6px; }

.dep-list { flex: 1; overflow-y: auto; padding: 6px 0; }
.dep-row { display: flex; gap: 10px; padding: 9px 14px; border-bottom: 1px solid #232833; align-items: flex-start; }
.dep-row:last-child { border-bottom: 0; }
.dep-row.dep-bad { background: rgba(245, 108, 108, .05); }
.dep-info { min-width: 0; flex: 1; }
.dep-name { font-size: 12px; color: #e8eaf0; }
.dep-detail { font-size: 11px; color: #8b93a3; margin-top: 2px; word-break: break-all; }
.dep-hint { font-size: 11px; color: #f5a524; margin-top: 3px; }
.empty-hint { flex: 1; display: flex; align-items: center; justify-content: center; gap: 6px; color: #8b93a3; font-size: 12px; }

.cfg-form { padding: 14px; display: flex; flex-direction: column; gap: 14px; }
.cfg-field label { display: block; font-size: 12px; color: #c6cddb; margin-bottom: 6px; }
.cfg-input-row { display: flex; gap: 6px; }
.cfg-input-row :deep(.el-input) { flex: 1; }
.cfg-hint { font-size: 11px; color: #6f7889; margin-top: 5px; line-height: 1.4; }
.cfg-actions { display: flex; justify-content: flex-end; }

.setup-build-card { flex: 1; min-height: 180px; }
.build-actions { flex: none; display: flex; gap: 8px; padding: 12px 14px 8px; }
.log-box {
  flex: 1; min-height: 0; overflow-y: auto; margin: 0 14px 14px; padding: 8px 10px;
  background: #12151b; border: 1px solid #262b36; border-radius: 6px;
  font-size: 11px; line-height: 1.6; color: #c6cddb;
}
.log-empty { color: #6f7889; }
.log-line { white-space: pre-wrap; word-break: break-all; }
.log-stderr { color: #f5a524; }
.log-cmd { color: #4a9eff; margin-top: 4px; }

.setup-foot {
  flex: none; display: flex; align-items: center; gap: 6px; font-size: 11px; color: #8b93a3;
}
.setup-foot code { color: #4a9eff; font-family: Consolas, monospace; }

.mono { font-family: Consolas, "Courier New", monospace; }
</style>
