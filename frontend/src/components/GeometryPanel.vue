<script setup>
import { computed, ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Close, Camera, Refresh, Upload, Aim, DataAnalysis, Position, InfoFilled } from '@element-plus/icons-vue'
import { api } from '../api'

const props = defineProps({ modelValue: { type: Boolean, default: false } })
const emit = defineEmits(['update:modelValue'])
const visible = computed({
  get: () => props.modelValue,
  set: (v) => emit('update:modelValue', v)
})

const tab = ref('calib')
const samples = ref([])
const calib = ref(null)
const selected = ref([])
const cols = ref(9)
const rows = ref(6)
const squareMm = ref(25)
const fixIntrinsic = ref(true)
const busy = ref('')
const poseFile = ref('')
const poseResult = ref(null)
const stereoF1 = ref('')
const stereoF2 = ref('')
const stereoResult = ref(null)
const decResult = ref(null)
const features = ref(1500)
const alpha = ref(1.0)
const undResult = ref(null)
const stamp = ref(Date.now())

// ---------- 平面标定（像素 ↔ 世界平面） ----------
const planeCalibs = ref([])
const planeMode = ref('auto')
const planeName = ref('default')
const planeResult = ref(null)
const planePickOpen = ref(false)
const planePickSrc = ref('')
const planePickStamp = ref(0)
const planePickMode = ref('click')       // click | roi
const planePickRoi = ref(null)
const planePickDrag = ref(null)
const planePickNatural = ref({ w: 0, h: 0 })
const planePickBusy = ref(false)
const planePickRoiStyle = computed(() => {
  const r = planePickRoi.value
  const n = planePickNatural.value
  if (!r || !n.w || !n.h) return {}
  return {
    left: (r.x / n.w * 100) + '%',
    top: (r.y / n.h * 100) + '%',
    width: (r.w / n.w * 100) + '%',
    height: (r.h / n.h * 100) + '%'
  }
})

function newPlanePoint() {
  return { u: 0, v: 0, x: 0, y: 0 }
}
const planePoints = ref([newPlanePoint(), newPlanePoint(), newPlanePoint(), newPlanePoint()])

const planeMatrixText = computed(() => {
  const m = planeResult.value && planeResult.value.matrix
  if (!m) return ''
  return m.map((row) => row.map((v) => Number(v).toFixed(5).padStart(11)).join(' ')).join('\n')
})
const planeResidualRows = computed(() => {
  const r = planeResult.value && planeResult.value.residuals
  if (!Array.isArray(r)) return []
  return r.map((v, i) => ({ i: i + 1, r: v }))
})

const calibRows = computed(() => {
  if (!calib.value || !calib.value.K) return []
  const K = calib.value.K
  return [
    { k: 'fx / fy', v: `${K[0][0].toFixed(2)} / ${K[1][1].toFixed(2)}` },
    { k: 'cx / cy', v: `${K[0][2].toFixed(2)} / ${K[1][2].toFixed(2)}` },
    { k: '畸变系数', v: (calib.value.dist ? calib.value.dist[0] : []).map((x) => x.toFixed(4)).join(', ') },
    { k: 'RMS', v: `${calib.value.rms != null ? calib.value.rms.toFixed(3) : '—'} px` },
    { k: '有效图', v: `${calib.value.count} 张 · ${calib.value.width}×${calib.value.height}` }
  ]
})

async function loadSamples() {
  try {
    const r = await api.get('/api/geometry/samples')
    samples.value = r.files || []
    if (!poseFile.value && samples.value.length) {
      const front = samples.value.find((f) => f.includes('front')) || samples.value[0]
      poseFile.value = front
    }
    // 棋盘图案重复、ORB 误匹配严重，立体默认选 stereo_ 开头的纹理对
    const pair = samples.value.filter((f) => f.includes('stereo'))
    const fallback = samples.value.filter((f) => !f.includes('stereo'))
    if (!stereoF1.value)
      stereoF1.value = pair[0] || fallback[0] || samples.value[0] || ''
    if (!stereoF2.value)
      stereoF2.value = pair[1] || fallback[1] || samples.value[1] || ''
  } catch (e) {
    ElMessage.error('读取样本失败：' + e.message)
  }
}

async function loadCalib() {
  try {
    const r = await api.get('/api/geometry/calib')
    calib.value = r.ok ? r : null
  } catch (e) {
    calib.value = null
  }
}

async function uploadOne(options) {
  const file = options.file
  const buf = await file.arrayBuffer()
  const res = await fetch(`/api/geometry/upload?name=${encodeURIComponent(file.name)}`, {
    method: 'POST',
    body: buf
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const data = await res.json()
  if (data.ok === false) throw new Error(data.error || '上传失败')
  return data
}

async function onUploadDone() {
  await loadSamples()
  ElMessage.success('已上传')
}

function togglePick(f) {
  const i = selected.value.indexOf(f)
  if (i >= 0) selected.value.splice(i, 1)
  else selected.value.push(f)
}

function pickAll() {
  selected.value = samples.value.filter((f) => !f.includes('stereo'))
}

async function runCalib() {
  if (!selected.value.length) {
    ElMessage.warning('请先勾选至少 3 张棋盘图')
    return
  }
  busy.value = 'calib'
  try {
    const r = await api.post('/api/geometry/calibrate', {
      files: selected.value,
      cols: cols.value,
      rows: rows.value,
      squareMm: squareMm.value,
      fixIntrinsic: fixIntrinsic.value
    })
    calib.value = r
    stamp.value = Date.now()
    if (r.ok) {
      const skipped = (r.skipped || []).length
      ElMessage.success(`标定完成：${r.count} 张有效${skipped ? `，跳过 ${skipped} 张` : ''}`)
    }
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function runPose() {
  if (!poseFile.value) return ElMessage.warning('请选择一张棋盘图')
  busy.value = 'pose'
  try {
    poseResult.value = await api.post('/api/geometry/pose', {
      file: poseFile.value, cols: cols.value, rows: rows.value, squareMm: squareMm.value
    })
    stamp.value = Date.now()
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function runUndistort() {
  if (!poseFile.value) return ElMessage.warning('请选择一张图')
  busy.value = 'undistort'
  try {
    undResult.value = await api.post('/api/geometry/undistort', {
      file: poseFile.value, alpha: alpha.value
    })
    stamp.value = Date.now()
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function runStereo() {
  if (!stereoF1.value || !stereoF2.value) return ElMessage.warning('请选择两张图')
  busy.value = 'stereo'
  try {
    stereoResult.value = await api.post('/api/geometry/stereo', {
      file1: stereoF1.value, file2: stereoF2.value, features: features.value
    })
    stamp.value = Date.now()
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function runDecompose() {
  busy.value = 'dec'
  try {
    decResult.value = await api.post('/api/geometry/decompose', { which: 'K' })
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function loadPlaneCalibs() {
  try {
    planeCalibs.value = await api.get('/api/calib/plane')
  } catch (e) {
    planeCalibs.value = []
  }
}

function addPlanePoint() {
  planePoints.value.push(newPlanePoint())
}

function removePlanePoint(i) {
  planePoints.value.splice(i, 1)
}

function isBlankPlanePoint(p) {
  return !Number(p.u) && !Number(p.v) && !Number(p.x) && !Number(p.y)
}

// 取点前清掉默认空白行：初始 4 行是给手工填写用的，若直接取点会变成
// 4 个空行 + 4 个取点，用户很难判断该填哪几行。取到的点本身不是空白
// （图像坐标非 0），因此不会误删已有点。
function appendPlanePoint(u, v) {
  planePoints.value = planePoints.value.filter((p) => !isBlankPlanePoint(p))
  planePoints.value.push({
    u: Math.round(u * 100) / 100,
    v: Math.round(v * 100) / 100,
    x: 0, y: 0
  })
}

function planeIdFromName(name) {
  const ascii = String(name || '')
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
  return ascii || ('calib_' + Date.now())
}

async function solvePlane() {
  const pts = planePoints.value.filter((p) =>
    [p.u, p.v, p.x, p.y].every((v) => Number.isFinite(Number(v))))
  if (pts.length < 2) {
    ElMessage.warning('至少需要 2 对图像点 / 世界点')
    return
  }
  busy.value = 'plane'
  try {
    const imagePoints = pts.map((p) => [Number(p.u), Number(p.v)])
    const worldPoints = pts.map((p) => [Number(p.x), Number(p.y)])
    const r = await api.post('/api/calib/plane/solve', {
      mode: planeMode.value, imagePoints, worldPoints
    })
    planeResult.value = { ...r, imagePoints, worldPoints, unit: 'mm' }
    ElMessage.success(`求解完成：${r.type} · RMS ${Number(r.rms).toFixed(3)}`)
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function savePlane() {
  if (!planeResult.value || !planeResult.value.matrix) {
    ElMessage.warning('请先求解')
    return
  }
  const name = (planeName.value || 'default').trim() || 'default'
  const id = planeIdFromName(name)
  busy.value = 'planeSave'
  try {
    const body = { ...planeResult.value, id, name }
    const r = await api.post('/api/calib/plane', body)
    planeName.value = r.name || name
    ElMessage.success(`已保存：${r.name || name}`)
    await loadPlaneCalibs()
  } catch (e) {
    ElMessage.error(e.message)
  } finally {
    busy.value = ''
  }
}

async function loadPlaneCalib(c) {
  try {
    const r = await api.get('/api/calib/plane/' + encodeURIComponent(c.id))
    planeName.value = r.name || r.id
    planeMode.value = r.type || 'auto'
    const wp = Array.isArray(r.worldPoints) ? r.worldPoints : []
    const ip = Array.isArray(r.imagePoints) ? r.imagePoints : []
    planePoints.value = ip.map((p, i) => ({
      u: Number(p[0] ?? 0), v: Number(p[1] ?? 0),
      x: Number(wp[i]?.[0] ?? 0), y: Number(wp[i]?.[1] ?? 0)
    }))
    planeResult.value = { ...r, ok: true }
    ElMessage.success(`已载入：${r.name || r.id}`)
  } catch (e) {
    ElMessage.error(e.message)
  }
}

async function removePlaneCalib(c) {
  try {
    await ElMessageBox.confirm(`删除平面标定「${c.name || c.id}」？`, '提示', { type: 'warning' })
  } catch {
    return
  }
  try {
    await api.del('/api/calib/plane/' + encodeURIComponent(c.id))
    await loadPlaneCalibs()
    ElMessage.success('已删除')
  } catch (e) {
    ElMessage.error(e.message)
  }
}

function openPlanePicker() {
  planePickStamp.value = Date.now()
  planePickSrc.value = '/api/source/image?v=' + planePickStamp.value
  planePickMode.value = 'click'
  planePickRoi.value = null
  planePickDrag.value = null
  planePickOpen.value = true
}

function naturalPoint(e) {
  const img = e.currentTarget
  const rect = img.getBoundingClientRect()
  if (!img.naturalWidth || !rect.width) return null
  return {
    x: (e.clientX - rect.left) * img.naturalWidth / rect.width,
    y: (e.clientY - rect.top) * img.naturalHeight / rect.height
  }
}

function onPickImgLoad(e) {
  const img = e.target
  planePickNatural.value = { w: img.naturalWidth || 0, h: img.naturalHeight || 0 }
}

function onPickDown(e) {
  if (planePickMode.value !== 'roi' || e.button !== 0) return
  const p = naturalPoint(e)
  if (!p) return
  planePickDrag.value = p
  planePickRoi.value = { x: p.x, y: p.y, w: 0, h: 0 }
  e.preventDefault()
}

function onPickMove(e) {
  if (!planePickDrag.value) return
  const p = naturalPoint(e)
  if (!p) return
  const s = planePickDrag.value
  planePickRoi.value = {
    x: Math.min(s.x, p.x), y: Math.min(s.y, p.y),
    w: Math.abs(p.x - s.x), h: Math.abs(p.y - s.y)
  }
}

async function onPickUp(e) {
  if (!planePickDrag.value) return
  const r = planePickRoi.value
  planePickDrag.value = null
  if (!r || r.w < 4 || r.h < 4) return
  planePickBusy.value = true
  try {
    const res = await api.post('/api/calib/point', {
      x: r.x, y: r.y, w: r.w, h: r.h
    })
    appendPlanePoint(res.x, res.y)
    ElMessage.success(`ROI 圆心 (${Number(res.x).toFixed(1)}, ${Number(res.y).toFixed(1)})`)
  } catch (err) {
    ElMessage.error(err.message)
  } finally {
    planePickBusy.value = false
    planePickRoi.value = null
  }
}

function onPickLeave() {
  planePickDrag.value = null
  planePickRoi.value = null
}

function onPlanePick(e) {
  if (planePickMode.value !== 'click') return
  const img = e.currentTarget
  const rect = img.getBoundingClientRect()
  if (!img.naturalWidth || !rect.width) return
  const u = (e.clientX - rect.left) * img.naturalWidth / rect.width
  const v = (e.clientY - rect.top) * img.naturalHeight / rect.height
  appendPlanePoint(u, v)
  ElMessage.success(`已取图像点 (${u.toFixed(1)}, ${v.toFixed(1)})，请填写世界坐标`)
}

watch(visible, (v) => {
  if (!v) return
  loadSamples()
  loadCalib()
  loadPlaneCalibs()
})
watch(tab, (v) => {
  if (v === 'dec' && !decResult.value) runDecompose()
  if (v === 'plane') loadPlaneCalibs()
})
</script>

<template>
  <el-drawer v-model="visible" size="640px" :with-header="false" class="sys-drawer" direction="rtl">
    <div class="sys-hd">
      <el-icon class="sys-hd-ico"><Aim /></el-icon>
      <span class="sys-hd-t">相机几何</span>
      <span class="sys-hd-sub">标定 → 位姿 → 极线 → 三角化</span>
      <span style="flex: 1"></span>
      <el-button text :icon="Close" size="small" @click="visible = false" />
    </div>

    <el-tabs v-model="tab" class="sys-tabs">
      <!-- ============ 标定 ============ -->
      <el-tab-pane name="calib">
        <template #label><el-icon><Camera /></el-icon><span style="margin-left:4px">标定</span></template>

        <div class="sys-sec">
          <div class="sys-row3">
            <div><div class="sys-label">内角点 列×行</div>
              <div class="geo-inline">
                <el-input-number v-model="cols" :min="3" :max="30" size="small" controls-position="right" />
                <span class="geo-x">×</span>
                <el-input-number v-model="rows" :min="3" :max="30" size="small" controls-position="right" />
              </div>
            </div>
            <div><div class="sys-label">方格边长 mm</div>
              <el-input-number v-model="squareMm" :min="1" :max="500" size="small" controls-position="right" />
            </div>
          </div>
          <div class="sys-switch" style="margin-top:12px">
            <div>
              <div class="sys-label">固定焦距与主点</div>
              <div class="sys-hint">平面标定在低噪数据上会退化（fx 跑到 1e5），开启后按长边像素给初值锁死；真实拍摄可关闭自由优化</div>
            </div>
            <el-switch v-model="fixIntrinsic" />
          </div>
        </div>

        <div class="sys-block-hd">
          <span class="sys-sub-t" style="margin:0">样本图（{{ samples.length }}）</span>
          <div class="geo-actions">
            <el-button size="small" @click="pickAll">全选</el-button>
            <el-button size="small" @click="selected = []">清空</el-button>
            <el-upload
              :show-file-list="false"
              :http-request="uploadOne"
              accept="image/*"
              multiple
              @success="onUploadDone"
            >
              <el-button size="small" :icon="Upload">上传</el-button>
            </el-upload>
          </div>
        </div>
        <div class="geo-files">
          <div
            v-for="f in samples"
            :key="f"
            class="geo-file"
            :class="{ on: selected.includes(f) }"
            @click="togglePick(f)"
          >
            <span class="geo-dot"></span>
            <span class="nm">{{ f.split('/').pop() }}</span>
          </div>
          <div v-if="!samples.length" class="sys-hint">
            还没有样本图。先运行 <code>python tools/make_chessboard.py</code>，或点「上传」选自己的棋盘照片。
          </div>
        </div>

        <div class="sys-actions">
          <el-button type="primary" :icon="Aim" :loading="busy === 'calib'" @click="runCalib">
            开始标定（{{ selected.length }} 张）
          </el-button>
        </div>

        <div v-if="calib" class="sys-block">
          <div class="sys-sub-t">标定结果</div>
          <div class="sys-kv" v-for="r in calibRows" :key="r.k">
            <span>{{ r.k }}</span><b class="mono">{{ r.v }}</b>
          </div>
          <el-table
            v-if="calib.perImage && calib.perImage.length"
            :data="calib.perImage"
            size="small"
            class="sys-table"
            max-height="180"
          >
            <el-table-column prop="file" label="图像" />
            <el-table-column label="重投影 RMS" width="120">
              <template #default="{ row }">{{ row.rmse.toFixed(3) }} px</template>
            </el-table-column>
          </el-table>
        </div>
      </el-tab-pane>

      <!-- ============ 平面标定 ============ -->
      <el-tab-pane name="plane">
        <template #label><el-icon><Aim /></el-icon><span style="margin-left:4px">平面标定</span></template>

        <div class="sys-sec">
          <div class="sys-row3">
            <div><div class="sys-label">标定类型</div>
              <el-select v-model="planeMode" size="small">
                <el-option label="自动（2点相似 / 3点仿射 / 4点以上单应）" value="auto" />
                <el-option label="2点相似" value="similarity" />
                <el-option label="3点/多点仿射" value="affine" />
                <el-option label="4点/多点单应" value="homography" />
              </el-select>
            </div>
            <div><div class="sys-label">名称 / ID</div>
              <el-input v-model="planeName" size="small" placeholder="default" />
            </div>
          </div>
          <div class="sys-hint">
            图像点通常来自定位/测量结果，世界点填 mm 或机器人坐标。2点求平移+旋转+均匀尺度；
            3点求仿射；4点求透视单应；更多点用最小二乘。点应覆盖工作区，避免共线。
          </div>
        </div>

        <div class="sys-block-hd">
          <span class="sys-sub-t" style="margin:0">对应点（{{ planePoints.length }}）</span>
          <div class="geo-actions">
            <el-button size="small" @click="addPlanePoint">添加行</el-button>
            <el-button size="small" :icon="Aim" @click="openPlanePicker">从当前图像取点</el-button>
          </div>
        </div>

        <el-table :data="planePoints" size="small" class="sys-table" max-height="260">
          <el-table-column label="#" width="40">
            <template #default="{ $index }">{{ $index + 1 }}</template>
          </el-table-column>
          <el-table-column label="图像 X">
            <template #default="{ row }">
              <el-input-number v-model="row.u" :controls="false" :precision="2" size="small" style="width:100%" />
            </template>
          </el-table-column>
          <el-table-column label="图像 Y">
            <template #default="{ row }">
              <el-input-number v-model="row.v" :controls="false" :precision="2" size="small" style="width:100%" />
            </template>
          </el-table-column>
          <el-table-column label="世界 X">
            <template #default="{ row }">
              <el-input-number v-model="row.x" :controls="false" :precision="3" size="small" style="width:100%" />
            </template>
          </el-table-column>
          <el-table-column label="世界 Y">
            <template #default="{ row }">
              <el-input-number v-model="row.y" :controls="false" :precision="3" size="small" style="width:100%" />
            </template>
          </el-table-column>
          <el-table-column width="42">
            <template #default="{ $index }">
              <el-button text :icon="Close" size="small" @click="removePlanePoint($index)" />
            </template>
          </el-table-column>
        </el-table>

        <div class="sys-actions">
          <el-button type="primary" :icon="Aim" :loading="busy === 'plane'" @click="solvePlane">求解</el-button>
          <el-button :disabled="!planeResult" :loading="busy === 'planeSave'" @click="savePlane">保存标定</el-button>
        </div>

        <div v-if="planeResult && planeResult.ok" class="sys-block">
          <div class="sys-sub-t">求解结果</div>
          <div class="sys-kv"><span>类型</span><b>{{ planeResult.type }}</b></div>
          <div class="sys-kv"><span>RMS</span><b>{{ Number(planeResult.rms).toFixed(4) }} mm</b></div>
          <div class="sys-kv"><span>最大残差</span><b>{{ Number(planeResult.maxResidual).toFixed(4) }} mm</b></div>
          <div class="sys-kv"><span>尺度</span><b>{{ Number(planeResult.scale).toFixed(6) }} mm/px</b></div>
          <div class="sys-kv"><span>旋转</span><b>{{ Number(planeResult.rotationDeg).toFixed(3) }}°</b></div>
          <div class="sys-sub-t">矩阵（图像 → 世界）</div>
          <pre class="sys-pre">{{ planeMatrixText }}</pre>
          <el-table
            v-if="planeResidualRows.length"
            :data="planeResidualRows"
            size="small"
            class="sys-table"
            max-height="160"
          >
            <el-table-column prop="i" label="#" width="50" />
            <el-table-column label="残差">
              <template #default="{ row }">{{ Number(row.r).toFixed(4) }} mm</template>
            </el-table-column>
          </el-table>
        </div>

        <div class="sys-block-hd">
          <span class="sys-sub-t" style="margin:0">已保存标定（{{ planeCalibs.length }}）</span>
          <div class="geo-actions">
            <el-button size="small" :icon="Refresh" @click="loadPlaneCalibs">刷新</el-button>
          </div>
        </div>
        <div class="geo-files">
          <div
            v-for="c in planeCalibs"
            :key="c.id"
            class="geo-file"
            @click="loadPlaneCalib(c)"
          >
            <span class="geo-dot"></span>
            <span class="nm">{{ c.name || c.id }}</span>
            <span class="dim">{{ c.type }} · RMS {{ Number(c.rms || 0).toFixed(3) }}</span>
            <el-button text :icon="Close" size="small" @click.stop="removePlaneCalib(c)" />
          </div>
          <div v-if="!planeCalibs.length" class="sys-hint">还没有保存的平面标定。</div>
        </div>
      </el-tab-pane>

      <!-- ============ 位姿 / 去畸变 ============ -->
      <el-tab-pane name="pose">
        <template #label><el-icon><Position /></el-icon><span style="margin-left:4px">位姿</span></template>

        <div class="sys-sec">
          <div class="sys-label">选择棋盘图</div>
          <el-select v-model="poseFile" size="small" style="width:100%" placeholder="选择样本">
            <el-option v-for="f in samples" :key="f" :label="f.split('/').pop()" :value="f" />
          </el-select>
          <div class="sys-hint" style="margin-top:6px">
            用已标定的内参解 PnP：输出旋转向量、平移向量、重投影误差与坐标系预览。
          </div>
        </div>

        <div class="sys-actions">
          <el-button type="primary" :icon="Position" :loading="busy === 'pose'" @click="runPose">计算位姿</el-button>
          <el-button :icon="Refresh" :loading="busy === 'undistort'" @click="runUndistort">去畸变</el-button>
        </div>

        <div class="sys-sec" v-if="undResult || poseResult">
          <div class="sys-label">去畸变强度 α</div>
          <div class="sys-slider">
            <el-slider v-model="alpha" :min="0" :max="1" :step="0.05" />
            <span class="sys-auto">{{ alpha.toFixed(2) }}</span>
          </div>
        </div>

        <div v-if="poseResult && poseResult.ok" class="sys-block">
          <div class="sys-sub-t">位姿</div>
          <div class="sys-kv"><span>距离</span><b>{{ poseResult.distance.toFixed(2) }} mm</b></div>
          <div class="sys-kv"><span>平移 t</span><b class="mono">{{ poseResult.tvec.map(v => v[0].toFixed(2)).join(', ') }}</b></div>
          <div class="sys-kv"><span>重投影</span><b>{{ poseResult.reprojErr.toFixed(3) }} px</b></div>
          <div class="sys-kv"><span>精化候选</span><b class="dim mono">
            raw {{ poseResult.candidates.raw.toFixed(3) }} / LM {{ poseResult.candidates.lm.toFixed(3) }} / VVS {{ poseResult.candidates.vvs.toFixed(3) }}
          </b></div>
          <div class="sys-kv"><span>求解器</span><b class="dim">RANSAC {{ poseResult.ransacInliers }} 内点 · Generic {{ poseResult.genericSolutions }} 解 · P3P {{ poseResult.p3pSolutions }} 解</b></div>
          <img class="geo-preview" :src="`${poseResult.preview}?v=${stamp}`" alt="" />
        </div>

        <div v-if="undResult && undResult.ok" class="sys-block">
          <div class="sys-sub-t">去畸变</div>
          <div class="sys-kv"><span>视场角</span><b>{{ undResult.fovX.toFixed(1) }}° × {{ undResult.fovY.toFixed(1) }}°</b></div>
          <div class="sys-kv"><span>焦距</span><b>{{ undResult.focal.toFixed(1) }} px</b></div>
          <div class="sys-kv"><span>有效区域</span><b class="mono">{{ undResult.roi.join(', ') }}</b></div>
          <div class="sys-kv"><span>一致性</span><b class="dim">remap vs undistort 差 {{ undResult.diffRemapVsSimple.toFixed(2) }} · 针孔 vs 鱼眼 差 {{ undResult.diffPinholeVsFisheye.toFixed(1) }}</b></div>
          <div class="geo-pair">
            <img class="geo-preview half" :src="`${undResult.previewSrc}?v=${stamp}`" alt="原图" />
            <img class="geo-preview half" :src="`${undResult.preview}?v=${stamp}`" alt="去畸变" />
          </div>
        </div>
      </el-tab-pane>

      <!-- ============ 立体 ============ -->
      <el-tab-pane name="stereo">
        <template #label><el-icon><DataAnalysis /></el-icon><span style="margin-left:4px">立体</span></template>

        <div class="sys-sec">
          <div class="sys-row3">
            <div><div class="sys-label">左图</div>
              <el-select v-model="stereoF1" size="small">
                <el-option v-for="f in samples" :key="f" :label="f.split('/').pop()" :value="f" />
              </el-select>
            </div>
            <div><div class="sys-label">右图</div>
              <el-select v-model="stereoF2" size="small">
                <el-option v-for="f in samples" :key="f" :label="f.split('/').pop()" :value="f" />
              </el-select>
            </div>
          </div>
          <div class="sys-label" style="margin-top:12px">ORB 特征数</div>
          <div class="sys-slider">
            <el-slider v-model="features" :min="200" :max="5000" :step="100" />
            <span class="sys-auto">{{ features }}</span>
          </div>
          <div class="sys-hint">
            两张图做 ORB 匹配 → 基础矩阵 / 本质矩阵 / 单应 → 位姿恢复 → 去畸变后三角化。
            棋盘这类重复图案会大量误匹配，验证请用纹理丰富的场景。
          </div>
        </div>

        <div class="sys-actions">
          <el-button type="primary" :icon="DataAnalysis" :loading="busy === 'stereo'" @click="runStereo">计算立体</el-button>
        </div>

        <div v-if="stereoResult && stereoResult.ok" class="sys-block">
          <div class="sys-sub-t">匹配</div>
          <div class="sys-kv"><span>特征点</span><b>{{ stereoResult.keypoints.join(' / ') }}</b></div>
          <div class="sys-kv"><span>匹配对</span><b>{{ stereoResult.matches }}</b></div>
          <div class="sys-kv"><span>内点</span><b class="dim">F {{ stereoResult.inliersF }} · H {{ stereoResult.inliersH }} · E {{ stereoResult.inliersE }}</b></div>
          <div class="sys-kv"><span>单应解</span><b class="dim">{{ stereoResult.homographySolutions }} 个（可见 {{ stereoResult.homographyVisible }}）</b></div>

          <div class="sys-sub-t">几何</div>
          <div class="sys-kv"><span>平移估计</span><b class="mono">{{ stereoResult.t2.map(v => v.toFixed(2)).join(', ') }} px</b></div>
          <div class="sys-kv"><span>内点率</span><b>{{ (stereoResult.inlierRatio * 100).toFixed(1) }}%</b></div>
          <div class="sys-kv"><span>三角化</span><b>{{ stereoResult.triangulated }} 点（有效 {{ stereoResult.validDepth }}）</b></div>
          <div class="sys-kv" v-if="stereoResult.depthRange && stereoResult.depthRange.length">
            <span>深度范围</span>
            <b>{{ stereoResult.depthRange[0].toFixed(1) }} ~ {{ stereoResult.depthRange[1].toFixed(1) }}</b>
          </div>
          <img class="geo-preview" :src="`${stereoResult.preview}?v=${stamp}`" alt="" />
        </div>
      </el-tab-pane>

      <!-- ============ 矩阵 ============ -->
      <el-tab-pane name="dec">
        <template #label><el-icon><InfoFilled /></el-icon><span style="margin-left:4px">矩阵</span></template>

        <div class="sys-hint" style="margin-top:8px">
          内参矩阵的 RQ 分解（K = M·Q）与重构误差，用来校验标定结果是否自洽。
        </div>
        <div class="sys-actions">
          <el-button size="small" :icon="Refresh" :loading="busy === 'dec'" @click="runDecompose">刷新</el-button>
        </div>
        <div v-if="decResult && decResult.ok">
          <div class="sys-kv"><span>重构误差</span><b>{{ decResult.reconstructError }}</b></div>
          <div class="sys-sub-t">M（上三角）</div>
          <pre class="sys-pre">{{ decResult.rq.M.map(r => r.map(v => v.toFixed(3).padStart(10)).join(' ')).join('\n') }}</pre>
          <div class="sys-sub-t">Q（正交）</div>
          <pre class="sys-pre">{{ decResult.rq.Q.map(r => r.map(v => v.toFixed(3).padStart(10)).join(' ')).join('\n') }}</pre>
          <div class="sys-sub-t">K</div>
          <pre class="sys-pre">{{ decResult.K.map(r => r.map(v => v.toFixed(3).padStart(10)).join(' ')).join('\n') }}</pre>
        </div>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="planePickOpen" title="从当前图像取点" width="760px" append-to-body>
      <div class="sys-hint">
        点击取点：直接点图像；ROI 找圆心：在标定圆上拖一个框，自动识别圆心。
        图像坐标会自动追加到表格，然后填写对应的世界坐标（mm / 机器人坐标）。
      </div>
      <el-radio-group v-model="planePickMode" size="small" style="margin:10px 0">
        <el-radio-button label="click">点击取点</el-radio-button>
        <el-radio-button label="roi">ROI 找圆心</el-radio-button>
      </el-radio-group>
      <div class="pick-wrap">
        <img
          :src="planePickSrc"
          alt="当前图像"
          @load="onPickImgLoad"
          @click="onPlanePick"
          @mousedown="onPickDown"
          @mousemove="onPickMove"
          @mouseup="onPickUp"
          @mouseleave="onPickLeave"
        />
        <div v-if="planePickRoi" class="pick-roi" :style="planePickRoiStyle"></div>
        <div v-if="planePickBusy" class="pick-busy">识别中…</div>
      </div>
    </el-dialog>
  </el-drawer>
</template>
