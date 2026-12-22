# 灰度匹配对齐 VisionMaster 的算子升级与示例方案（合并版）

> 审查并合并「灰度匹配示例设计」与「角度搜索提速专项」两份方案，形成统一实施方案：
> 把 `template_match` 从"平移 + 缩放的 NCC 匹配"升级为对齐海康 VisionMaster 灰度匹配的
> "**平移 + 缩放 + 旋转 + 金字塔 + 亚像素**"灰度匹配，并配套一个软件自动生成的示例
> （场景 + 模板 + 判定链）。默认参数下与现有行为完全兼容。

---

## 1. 调研结论：海康 VisionMaster 灰度匹配的能力模型

**原理与定位**
- 灰度匹配 = 对整幅图**灰度值**做滑窗相关匹配（NCC），与形状匹配（梯度轮廓，Linemod 类）相对；
- 适用：轮廓对比度低、轮廓杂乱、弱纹理目标；官方提示速度慢、鲁棒性弱于形状匹配；
- 术语澄清：VM 的「模板匹配（高精度/快速匹配）」与 Halcon Shape-based Matching 同属**轮廓（梯度方向）匹配**——即本项目的 `contour_match`；灰度匹配与之互补而非重复。

**模板配置**
- 金字塔层数（唯一建模参数，下采样加速）；
- 起始角度 / 终止角度 / 角度步长（旋转模板搜索）；
- 掩膜（屏蔽区）。

**运行参数**
- 最小匹配分数（0~1）；最大匹配个数（1~1000，默认 1）；
- 角度范围（默认 -45~45°，可 ±180）；缩放范围；
- 最大重叠率（0~100%，默认 50）；排序类型（分数 / 角度 / X / Y）；
- 定位类型：直接映射 / 二次修正（≈亚像素精修）；
- 超时控制、延拓阈值（形状匹配概念；匹配极性灰度匹配不涉及）。

**调参经验**：阈值取稳定分数下方 10~20 分（常 0.7~0.8）；角度范围按实际旋转需要设置；多目标重叠率 30~50。

---

## 2. 现状审查与差距

`TemplateMatchOp`（ops.h）现状：输入/模板自动转灰度 → `cv::matchTemplate`（ccoeff/ccorr/sqdiff）→ 多尺度逐尺度全图滑窗 → 尺度内峰值邻域抑制 + 全局 IoU>0.3 NMS（固定值）→ 阈值过滤 → 画框。

| VM 能力 | 现状 | 合并后处理 |
|---|---|---|
| 旋转匹配（范围+步长） | ❌ | v2 新增 `angleMin/angleMax/angleStep` |
| 金字塔加速 | ❌（全分辨率滑窗） | v2 新增 `pyramid`（顶层粗搜 → 逐层精修） |
| 最大重叠率 | ⚠️ 固定 IoU 0.3 NMS | 参数化 `maxOverlap`；**旧行为路径保持固定 0.3 等价** |
| 排序类型 | ❌ 固定分数 | 新增 `sort`（score/x/y） |
| 亚像素/二次修正 | ❌ | 新增 `subpixel`（**默认 false 保证旧示例严格回归**，示例开 true） |
| 超时控制 | ❌ | 新增 `timeoutMs`（0=不限） |
| 搜索 ROI | ❌（feature_match 有，本算子没有；提速稿曾误写为"既有机制"，已修正为 v2 新增） | 新增 `searchMode=all/roi + roiX/Y/W/H`（百分比，风格对齐 feature_match） |
| 绘制角度 | ❌ 只有框 | 新增 `drawCenter/drawAngle/drawIndex`（角度弧 + 数值） |
| 阈值命名 | `threshold`（UI 显示"阈值"） | ParamPanel 标签改为「最小匹配分数」，对齐 VM 用语 |

---

## 3. 算子设计 v2

### 3.1 参数表（默认值 = 旧行为，保证兼容）

| 参数 | 类型 / 默认 | 说明 |
|---|---|---|
| `asset` / `method` / `threshold` / `maxCount` / `scaleMin/Max/Steps` | 同现有 | 不变；`threshold` UI 改显「最小匹配分数」 |
| `angleMin` / `angleMax` / `angleStep` | float / 0, 0, 1 | 旋转搜索；范围为 0 = 不旋转（旧行为） |
| `pyramid` | int 1~4 / 1 | 1 = 旧全分辨率路径；≥2 = 顶层粗搜 → 逐层精修 |
| `maxOverlap` | float 0~100 / 30 | v2 路径的旋转矩形重叠率去重；示例配置用 VM 惯例 50 |
| `searchMode` / `roiX/roiY/roiW/roiH` | enum + float / all, 0,0,100,100 | 搜索区限定（ROI 内做全角度搜索） |
| `sort` | enum score/x/y / score | 结果排序 |
| `subpixel` | bool / false | 峰值 x/y/angle 三维抛物线插值（≈VM 二次修正） |
| `timeoutMs` | int ≥0 / 0 | 粗搜循环内检查；超时返回已得候选 |
| `draw` / `drawCenter` / `drawAngle` / `drawIndex` | bool / true,false,false,false | 绘制开关对齐轮廓匹配 |

### 3.2 搜索流水线（提速策略内置为固定策略，不再单列专项）

1. 角度序列 = angleStep 均匀采样（末端补 angleMax）；尺度序列沿用现有逻辑；
2. **粗搜**（pyramid≥2 时在 1/4 顶层）：粗层角度步长自动 ×3（5°→15°），每（角度×尺度）一次小图 matchTemplate；峰值 ≥ **阈值×0.85** 入候选（剪枝，统一原 0.9/0.85 两种表述）；
3. **精修**：候选回投原图，按分数取 topN = maxCount×3；每个候选在模板外扩 25% 的局部 ROI 内，只细化「粗层最优角 ±2 步」，逐层（1/2 → 1/1）精搜；
4. **亚像素**（subpixel=true）：x/y/angle 各做 3 点抛物线插值；
5. **去重**：旋转矩形按 `maxOverlap` 重叠率抑制（分数降序保留）；
6. **排序** + 截断 maxCount；`timeoutMs` 检查点在粗搜循环内；
7. **模板预处理**：参与旋转的模板按外接圆裁剪/补边，避免旋转后尺寸抖动。

**输出**：`items/boxes[] = {index, score, cx, cy, w, h, angle, points×4}`、`count/best`；
**绘制**：旋转框 + 中心十字 + `(cx,cy) wxh`（drawCenter）+ 角度弧与 `ang x.x deg`（drawAngle）+ `#n`（drawIndex），复用 `drawHudText` / `drawAngleArc`。

### 3.3 兼容性红线

- `pyramid=1 && 角度范围 0`：**直接走旧实现路径**（含固定 IoU 0.3 NMS、无亚像素），结果与升级前**逐位一致**；
- 旧「模板匹配」「工业件匹配」示例不改参数，回归要求分数/位置/数量完全一致。

---

## 4. 示例设计：`灰度匹配·旋转工件`（key `graymatch`）

**场景与模板（软件自动生成，走 `/api/demo/scene` 体系）**
- key `gray-match`：640×480 拉丝金属背景 + **4 个灰度纹理工件**（圆形凸台 + 十字刻线 + 点阵编号），旋转 **-28° / 12° / 47° / -65°**，位置固定 seed、轻微光照不均 + 低噪声；
- `GET /api/demo/scene/gray-match` → 场景 PNG（真值含 4 目标角度表）；
- `GET /api/demo/scene/gray-match/template` → 模板 PNG（某工件 0° 灰度裁剪，约 120×90）。

**Demo 配置（传统视觉示例组新增卡片）**
- 生成流程：拉取场景上传为数据源 → 模板 PNG 上传为资产（组「内置示例」，名 `示例·灰度匹配模板`）→ 建管线 `数据源 → 灰度 → 模板匹配 → 条件判定`；
- 默认参数（对齐 VM 惯例）：
  `method=ccoeff, threshold=0.7, maxCount=4, scale 1.0 单档,`
  `angleMin=-70, angleMax=70, angleStep=5, pyramid=2,`
  `maxOverlap=50, sort=score, subpixel=true,`
  `draw+drawCenter+drawAngle+drawIndex`
- 判定链：`condition count == 4`；
- hint：`输出分数 / 中心 / 角度；角度范围与步长可在参数面板调整`；
- 卡片徽标：位置 / 角度 / 编号 / 判定；
- UI：示例弹窗「传统视觉示例」组新增卡片；ParamPanel 自动渲染新参数（无需改前端控件渲染）。

---

## 5. 验收标准

1. **回归**：旧「模板匹配」「工业件匹配」默认参数逐位一致（分数、位置、数量）；
2. **命中**：gray-match 场景 4 工件全中，角度误差 ≤ angleStep/2（±2.5°，亚像素后更小）；
3. **性能**（合并后的统一口径）：640×480、120×90 模板、角度 -70~70° 步长 5°（29 全角 / 粗层 10 角）、金字塔 2：粗搜 ~15ms + 候选精修 ~300ms ≈ **0.4s/帧（CPU）以内**——比逐角度全图滑窗（≈1s）快 3~5 倍；开半幅 ROI **< 0.15s**；FFT 频域多角度相关列为二期可选（≈0.15s，实现复杂度中等）；`timeoutMs` 兜底保证节拍；
4. **开关**：drawCenter/drawAngle/drawIndex 逐项生效且不影响 stats 数值；
5. **闭环**：示例生成 → 运行 → 预览旋转框/角度 → 判定 OK；删除后可重新生成；`maxOverlap=50` 时相邻工件不互相吞并。

---

## 6. 实施清单

1. `backend/src/engine/ops.h`：`TemplateMatchOp` v2（旋转 / 金字塔 / ROI / 重叠率 / 排序 / 亚像素 / 超时 / 绘制开关；兼容红线旧路径保留）；
2. `frontend/src/components/ParamPanel.vue`：`threshold` 标签改「最小匹配分数」；
3. `backend/src/engine/demo_gen.h`：`gray-match` 场景 + 模板渲染 + 真值角度表；
4. `frontend/src/App.vue`：`graymatch` 示例配置（场景 + 模板获取、判定链）；
5. 冒烟：旧示例回归对比 → gray-match 示例 UI 生成与运行截图 → 性能计时；
6. 构建（后端 Release + 前端 bundle，核对时间戳）→ 重启应用 → 提交推送 → 记忆文件。

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| 角度×尺度搜索耗时爆炸 | 金字塔粗搜 + 粗层步长 ×3 + 剪枝 + ROI + timeoutMs；FFT 频域方案二期可选 |
| NCC 对光照/遮挡敏感（VM 同样提示） | 示例场景光照变化轻微；hint 说明适用边界（弱纹理/低对比度优先） |
| 旧示例回归风险 | 兼容红线：默认参数走旧路径逐位一致；冒烟先跑回归再跑新示例 |
| 模板旋转后边缘截断 | 参与旋转的模板按外接圆裁剪/补边；"延拓阈值"类参数暂缓 |

---

## 8. 附：VM 术语 ↔ 本项目参数速查

| VM 术语 | 本项目参数 |
|---|---|
| 最小匹配分数 | `threshold` |
| 最大匹配个数 | `maxCount` |
| 角度范围 / 角度步长 | `angleMin/angleMax/angleStep` |
| 缩放范围 | `scaleMin/scaleMax/scaleSteps` |
| 最大重叠率 | `maxOverlap` |
| 金字塔层数 | `pyramid` |
| 排序类型 | `sort` |
| 定位类型·二次修正 | `subpixel=true` |
| 超时控制 | `timeoutMs` |
| 搜索区域 | `searchMode=roi + roiX/Y/W/H` |


---

## 9. 实施状态（2026-12-22 已完成并验证）

**算子 v2（ops.h TemplateMatchOp）**
- 新参数：angleMin/Max/Step（默认 0/0/5）、pyramid（默认 1）、maxOverlap（默认 30）、searchMode+roiX/Y/W/H、sort、subpixel（默认 false）、timeoutMs、drawCenter/drawAngle/drawIndex；
- 兼容红线落实：`pyramid=1 且角度范围 0` 直接走旧实现（旧代码原样保留在 if 分支内），默认参数逐位一致；
- 关键实现细节：模板旋转用 `warpAffine(BORDER_REPLICATE)` 且 **getRotationMatrix2D 传 -angle**（OpenCV 正角在 y 向下坐标系为逆时针，与项目 cos/sin 约定相反，取负后输出角度与 OBB/绘制一致）；旋转 IoU 用 `intersectConvexConvex`；金字塔顶层粗搜（粗层步长 ×3、剪枝 ≥阈值×0.85）→ 逐层小 ROI 精修（±2 步）→ 亚像素（x/y/angle 三维抛物线）；stats 增加 `items`（含 score/cx/cy/w/h/angle/points）。

**示例资产与接入**
- `demo_gen.h` 新增 classic 场景 `gray-match`（4 个 180° 旋转对称的纹理工件，-28°/12°/47°/-65°，真值角度表）+ `GET /api/demo/scene/gray-match/template`（0° 模板 120×96）；
- `App.vue` classic 示例 `graymatch`（灰度匹配·旋转工件）：场景/模板自动生成上传，默认参数对齐 VM（-70~70° 步长 5°、金字塔 2、重叠率 50、亚像素开），判定链 count==4；
- ParamPanel `threshold` 标签改「最小匹配分数」。

**验证结果**
- API 计时（640×480、120×96 模板、29 全角/粗层 10 角、金字塔 2）：**节点耗时 96~114ms**，远优于 0.4s 目标；
- 精度：4/4 命中，位置差 0.0px，角度误差 **0.13° / 0.17° / 0.67° / 0.74°**（验收线 ±2.5°）；
- 回归：旧「模板匹配」示例走旧路径，3 处 · 最高 1.00，行为不变；「工业件匹配」正常；
- UI 闭环：示例弹窗生成 → 运行 → 命中「4 处 · 最高 0.94」→ 判定值 4 通过，截图目检旋转框/中心/角度/序号绘制齐全；处理耗时 88.5ms（含渲染）。

**提交**：见 git log（feat: 灰度匹配 v2）。
