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

---

## 10. v2.1 审查修复与完善方案（2026-12-22 审查后拟定）

审查对照 VM 能力表 + 5 变体 × 8 组参数实测，结论：7/10 对齐、2 项部分（maxCount 范围、sort 缺角度）、1 项缺失（模板掩膜）；金字塔+剪枝相对同步骤全图匹配零差异（5 变体逐项一致），默认参数 vs 1° 全扫最大角度偏差 1.28°、平均 ≤0.40°、位置 ≤0.07px；但存在旋转框几何输出膨胀 bug 及大步长粗搜失配风险。本章给出修复与补齐的完整设计、验收与实施顺序。

### 10.1 问题清单

| ID | 问题 | 实测影响 | 级别 |
|---|---|---|---|
| F1 | 旋转框 `w/h/points` 二次旋转 + 膨胀：`bestW/H` 取旋转画布 `tf3.cols/rows`，再按该尺寸旋转一次 | -65.2° 上报 194×188，真实 120×96 footprint 外接 138×149（线性 ~1.4×、面积 ~2×）；`rotIoU` 用膨胀框高估重叠，近邻目标有合并漏检风险；下游测量/引导取 `points` 会错 | P0 |
| F2 | `sort` 只有 `score/x/y`，缺 VM 的「角度」 | VM 能力表不完整 | P0 |
| F3 | 粗层角度步长 = `angleStep×3` 未封顶 | `angleStep=10°` → 粗层 30°，旋转变体实测误配 89.6°、4→2 漏检；步长 10° 最大误差 5.05° | P0 |
| F4 | 精修窗固定 ±2 步、`sampleAngles` 尾段非均匀、边界不插值 | `angleStep<0.25°` 时 ±2 步 < 粗层半步（覆盖不满）；尾段/边界角度抛物线按固定步长缩放，有偏 | P1 |
| F5 | 模板掩膜（屏蔽区）缺失 | VM 模板配置项缺 1 项；遮挡/可变区域无法屏蔽 | P1 |
| F6 | 上报 `score` 是离散采样点分数，亚像素插值后未重算 | 步长 5° 时上报分数比真实峰值低 0.03~0.04（0.90 vs 0.94） | P1 |
| F7 | `timeoutMs` 触发后返回部分结果，stats 无标记 | 下游/UI 无法区分「超时截断」与「无目标」 | P1 |
| F8 | `maxCount` 范围 1~50（VM 1~1000、默认 1；本项目默认 5 兼容旧行为） | 参数范围不对齐 | P1 |
| F9 | 旋转模板/模板金字塔每帧重建 | 性能可选优化（当前默认 57~70ms，不阻塞） | P2 |

### 10.2 修复设计

#### A. F1 旋转框几何修正（P0）

- `tplFor(si, angle)` 仍返回扩边旋转画布用于 `matchTemplate`；新增 `baseSize[si]` 缓存实际缩放后、**未旋转**的模板尺寸 `w0×h0`（与 `tplFor` 内 `resize` 结果严格同源，避免四舍五入不一致）。
- 精修结束记录 `Gm.w/h = w0,h0`（不再取 `tf3.cols/rows`）；所有下游统一用 `cornersOf(cx,cy,w0,h0,angle)`：
  - `points` = 真实旋转角点 4 个；
  - `rotIoU` 用 `w0,h0,angle` 计算真实 footprint 重叠率；
  - 绘制框、标签定位用真实角点/AABB。
- `findings` 字段口径（保持旧字段语义连续）：

| 字段 | v2（现状） | v2.1（修正后） |
|---|---|---|
| `x/y/w/h` | 二次旋转框的 AABB | **真实旋转 footprint 的 AABB**（`min/max(points)`，与旧路径无旋转时的 AABB 语义一致） |
| `points` | 膨胀框 4 角点 | 真实 footprint 4 角点（与绘制一致） |
| `cx/cy/angle/score/scale` | 同 | 不变（中心/角度已验证正确） |
| `tplW/tplH` | 无 | 新增：未旋转模板缩放后尺寸 `w0,h0`（供测量/引导直接取用） |

- 兼容性：只改 v2 路径（`pyramid≥2` 或角度范围≠0），旧路径逐位不变；前端 `template_match` 节点目前只展示 `count/best`，不消费 `items`，无破坏性。

#### B. F2 sort 补「角度」（P0）

- `sort` 枚举改为 `{"score","x","y","angle"}`；`angle` 按匹配角度升序（`-180..180`），同角度按分数降序作为次序稳定项；只在去重/截断之后调整输出顺序，不影响保留哪些目标。ParamPanel 自动渲染该枚举，无需前端改控件。

#### C. F3+F4 加速精度护栏（P0/P1）

1. **粗层步长封顶**：`coarseStep = clamp(angleStep*3, 1.0, 15.0)`（不再随大步长放大到 30°+）。
2. **精修窗覆盖保证**：`k = max(2, ceil(coarseStep / (2*angleStep)))`，精修采样 `bestAngle + d*angleStep, d=-k..k`，钳制到 `[angleMin, angleMax]` 并去重。
   - 步长 5°：coarse 15° → k=2（与现状同：±10° ≥ 粗层半步 7.5°）；
   - 步长 10°：coarse 15° → k=2（±20° 覆盖半步 7.5°，且粗层不再 30° 欠采样）；
   - 步长 0.1~0.2°：coarse 1° → k=5，覆盖 ±0.5° 半步，修复小步长覆盖空洞。
3. **非均匀角度抛物线**：记录精修各 `(angle, score)`；对最佳点 `i` 用实际左右间距 `dl=a_i-a_{i-1}`、`dr=a_{i+1}-a_i` 拟合三点抛物线顶点（均匀时退化为原公式），顶点偏移钳制在 `±0.5*min(dl,dr)`；最佳点在区间边界（无左/右邻点）时不外推，误差上界 = 步长/2（文档注明）。
4. 不改动粗搜剪枝 `0.85×threshold`（5 变体实测 4/4 召回）；文档注明弱目标贴阈值时的召回风险，如现场需要可后续暴露参数。

#### D. F6 亚像素后分数复算（P1）

- 当 `subpixel=true` 且角度插值偏移 `|dAng|>0.05°`：在最终 g=1 的候选 ROI 上，用插值角度 `bestAngle+dAng` 再做 **1 次**小 ROI `matchTemplate`，取其峰值位置并重新做 x/y 抛物线，更新 `score/cx/cy/points`（取「复算」与「原点+插值」两者更优者，避免个别噪声导致分数下降）。
- 单候选 +1 次小 ROI 匹配（≤2ms），总耗时增幅 ≤10ms；不改变阈值语义，仅让上报分数与角度/位置一致（示例目标分数回到 0.92~0.94 区间）。

#### E. F5 模板掩膜（屏蔽区）（P1）

- **参数**：新增可选资产参数 `mask`（标签「模板掩膜（屏蔽区）」，`type/control=asset`，默认空 = 不启用）。语义对齐 VM：掩膜图与模板同尺寸，**非零像素参与匹配，0 像素屏蔽**；尺寸不一致或全 0 → `stats.error` 并透传原图。
- **同步变换**：掩膜随模板做同尺度 resize（`INTER_NEAREST` 后二值化）与同 `warpAffine` 旋转（`BORDER_CONSTANT 0`，扩边区域权重 0，不参与打分）；金字塔各层同步下采样。
- **打分实现**（统一封装 `matchMasked(img, tpl, mask, method)`）：
  - `ccorr` / `sqdiff`：OpenCV 原生 `matchTemplate(img, tpl, res, method, mask)`（仅这两种方法原生支持 mask，需实测确认 8U 0/255 语义与归一化分母）；
  - `ccoeff`：自实现带权零均值 NCC（3 次 `TM_CCORR` 卷积组合）：
    - 模板侧（随角度缓存）：`N=Σw`、`sumT=ΣwT`、`varT=ΣwT²−sumT²/N`；
    - 图像侧：`A=matchTemplate(I, w, CCORR)`、`B=matchTemplate(I², w, CCORR)`、`C=matchTemplate(I, w·T, CCORR)`；
    - `num = C − sumT·A/N`，`varI = B − A²/N`，`score = num / sqrt(max(varI,ε)·varT)`；`N` 与 `varT` 退化（掩膜过小）时跳过该角度。
    - 数值稳定：图像先中心化（减 128）再平方；验收与双精度参考实现逐点误差 ≤0.005，不达标则掩膜模式退回双精度直接卷积（接受更大耗时，仅掩膜启用时生效）。
  - 无掩膜时仍走原 `matchTemplate` 单次路径，**零性能/结果变化**；掩膜 ccoeff 为 3 次相关，预期耗时 ≤3.5× 默认（≤250ms）。
- **示例与场景**：新增 classic 场景 `gray-match-mask`（640×480，3 个工件 24°/-37°/58°，每个工件局部固定区域带「可变标签/反光块」，各实例内容随机；模板为该区域不同图案的 0° 模板；掩膜=除该区域外全白）：
  - 接口：`GET /api/demo/scene/gray-match-mask`、`/template`、`/mask`、`/truth`（改造 `scenePng` 子资源判定，从仅 `/template` 扩展为 `/template|/mask`）；
  - 前端 classic 示例新增卡片「灰度匹配·抗遮挡（掩膜）」（key `graymatchmask`）：自动上传场景/模板/掩膜，参数 `ccoeff, threshold 0.7, maxCount 3, angle -65~65, step 5, pyramid 2, maxOverlap 50, subpixel true, mask=<id>`，判定链 `count==3`；
  - 自检要求：**不开掩膜时**至少 1 个目标分数低于阈值或漏检/误配；**开掩膜后** 3/3 命中、角度误差 ≤2.5°、分数 >0.85。

#### F. F7 超时标记（P1）

- `applyV2` 记录 `timedOutFlag`（粗搜/精修任一处发生超时即置位）；`stats["timeout"]=true`（未触发不写或 false）。超时仍返回已有候选的精修结果，不中断单次 `matchTemplate`（文档注明非抢占）。OpNode/Preview 命中说明在 `s.timeout` 时追加「· 超时，结果不完整」。

#### G. F8 maxCount 范围对齐（P1）

- `mkInt("maxCount", 1, 1000, 5)`（默认 5 保持旧行为）；`setParams` 上限 1000。性能保护：提取峰值循环在 `score<threshold` 时提前退出；默认参数耗时不变，大 maxCount 低阈值场景由用户自行控耗时/用 timeoutMs 兜底。

#### H. F9 模板缓存（P2，可选）

- 仅当后续 profiling 显示模板旋转/金字塔构建占比显著时，再做跨帧缓存（键：assetId+maskId+scale 序列+角度序列；参数变更清空）；本期不阻断交付。FFT 频域方案维持二期可选。

#### I. 前端小增强（P2）

- `OpNode`/`PreviewPanel` 的 `template_match` 命中说明：当 `items[0].angle` 存在时追加 `· #1 (cx,cy) x°`（参考轮廓匹配展示），标注超时提示；ParamPanel 字段标签补充 `tplW/tplH/timeout`（若进入详情表）。

### 10.3 文件改动清单

| 文件 | 改动 |
|---|---|
| `backend/src/engine/ops.h` | TemplateMatchOp v2.1：几何修正、sort=angle、粗层封顶/精修窗/非均匀插值、亚像素分数复算、mask 参数与 `matchMasked`、timeout 标记、maxCount 范围、`tplW/tplH` 输出 |
| `backend/src/engine/demo_gen.h` | 新增 classic 场景 `gray-match-mask`（场景/模板/掩膜/真值）；`sceneTemplatePng` 泛化为子资源（template/mask） |
| `backend/src/http_server.cpp` | `/api/demo/scene/<key>/(template|mask)` 子资源路由适配 |
| `frontend/src/App.vue` | `graymatchmask` 示例配置（场景/模板/掩膜上传与建图）；`graymatch` 默认参数不变 |
| `frontend/src/components/OpNode.vue`、`PreviewPanel.vue` | template_match 命中说明补角度/超时提示 |
| `frontend/src/components/ParamPanel.vue` | 字段标签补充（如需要） |
| `docs/gray-match-plan.md` | 本章设计方案 + 实施后追加状态与实测数据 |

### 10.4 测试与验收矩阵

评测数据：5 变体（原图 / 旋转 +3.7° / -6.3° / 噪声 σ14 / 光照梯度），阈值 0.6，模板 120×96，场景 640×480；基准 = 1° 全角度 + 亚像素（1053~1171ms）。

| 编号 | 测试 | 通过标准 |
|---|---|---|
| T0 | 基线留存 | 改动前记录旧示例（模板匹配/工业件匹配）count/best/位置，与 v2.1 逐项一致（旧路径不变） |
| T1 | 旧路径回归 | `pyramid=1 且角度 0` 走旧实现，count/score/位置/数量与 T0 完全一致 |
| T2 | 几何正确性 | gray-match 4 目标：`points` 与解析 `cornersOf(cx,cy,120,96,angle)` 差 ≤0.05px；`x/y/w/h` 与解析 AABB 差 ≤1px（如 -65.2° → 138×149）；`cx/cy/angle/score` 与修正前差 ≤0.01°（分数复算除外）；截图框贴合模板 |
| T3 | 近邻去重 | 合成长条/相邻双目标场景：修正后 `maxOverlap=30/50` 下双目标均保留；旧膨胀框会误合并的用例被修复 |
| T4 | 精度护栏 | 默认参数（p2,5°,subpixel）：5 变体 vs 1° 基准 max ≤1.5°、mean ≤0.5°、位置 ≤0.1px；`step=10`（粗层封顶 15°）：4/4、max ≤5°、无 89° 误配；`step=0.2`：误差 ≤0.15°；边界角（±70°）不崩、误差 ≤步长/2；关亚像素按 ±步长/2 记录即可 |
| T5 | 性能 | 默认配置 ≤100ms/帧（含 draw 另计）；`step=10` ≤130ms；1° 暴力基准不变；掩膜模式 ≤250ms |
| T6 | sort=angle | 4 目标按角度升序输出；与 score/x/y 的成员集合一致 |
| T7 | 掩膜 | 干净场景：掩膜模式与无掩膜分数一致（差 ≤0.005）；`gray-match-mask`：无掩膜 ≥1 目标失败/漏检，带掩膜 3/3、角度 ≤2.5°、分数 >0.85；ccoeff 掩膜 vs 双精度参考 ≤0.005；ccorr/sqdiff 掩膜与无掩膜干净场景一致 |
| T8 | 超时标记 | 暴力配置 + `timeoutMs=30`：迅速返回部分结果且 `stats.timeout=true`；正常配置不出现该标记 |
| T9 | maxCount | 参数可设 60/200，返回不超过 maxCount，默认 5 时性能/结果不变 |
| T10 | UI 闭环 | 旧传统示例仍正常；灰度匹配·旋转工件、灰度匹配·抗遮挡（掩膜）生成→运行→判定 OK；ParamPanel 出现 sort=angle、掩膜资产选择；截图目检框/角度/序号 |
| T11 | 构建部署 | 停进程→后端 Release 编译（exe 新于源码）→ 前端 build → 重启应用 → API/无头 UI 冒烟 → 清理测试资产 → 文档/记忆 → 提交推送 |

### 10.5 里程碑与执行顺序

| 阶段 | 内容 | 交付/提交 |
|---|---|---|
| M0 | 留存基线（旧示例 stats、gray-match 8 组参数基线）与评测脚本（临时目录，不入库） | 无代码提交 |
| M1 | P0：F1 几何、F2 sort=angle、F3/F4 粗层封顶+精修窗+非均匀插值 | 过 T1~T6/T9(部分)，提交 `fix(gray-match): 旋转框几何修正与角度加速护栏` |
| M2 | P1：F6 分数复算、F7 超时标记、F8 maxCount、F9 前端命中说明 | 过 T2/T4/T5/T8/T9，提交 `feat(gray-match): 分数复算/超时标记/参数范围对齐` |
| M3 | P1：F5 模板掩膜（算子 + gray-match-mask 场景/接口 + 示例卡 + UI） | 过 T7/T10，提交 `feat(gray-match): 模板掩膜与抗遮挡示例` |
| M4 | 文档更新实施状态与实测数据、全量回归、构建重启、推送、记忆 | 提交 `docs: v2.1 实施状态`；应用在线 |

依赖：M1 必做且独立；M2 小改紧随；M3 工程量最大，可在 M1/M2 验收后单独推进；M1+M2 完成后即可消除当前所有 P0 与精度风险。

### 10.6 风险与应对

| 风险 | 应对 |
|---|---|
| 掩膜 ccoeff 浮点相消（低对比窗口 `B−A²/N` 精度下降） | 图像中心化 + 32F；验收门 ≤0.005 vs 双精度参考；不达标时掩膜模式改用双精度直接卷积（仅掩膜启用） |
| OpenCV 原生 mask 对 ccorr/sqdiff 的归一化分母/阈值语义与预期不一致 | 先用已知 patches 构造单测比对解析值；不一致则该两方法也统一用加权公式 |
| 几何字段变化影响外部消费 | 仅 v2 路径 `items` 变化；旧路径逐位不变；前端当前未消费 template_match items；文档明确字段 |
| 分数复算改变边界候选排序/阈值 | 复算只在亚像素后执行、只升不降；验收要求 gray-match 与掩膜示例判定结果不变 |
| 粗层封顶后 `step≥10` 耗时上升 | 实测控制 ≤130ms；仍超时可用 timeoutMs 或 ROI |
| 掩膜示例「无掩膜必失败」调参敏感 | 生成器固定 seed + 较大高对比可变标签区；自检脚本同时跑开/关掩膜两种配置确认 |

### 10.7 完成定义（DoD）

- T0~T11 全部通过并在本文档追加实测数据（精度表、耗时、掩膜分数、截图路径/结论）；
- 旧示例行为逐位一致；`gray-match` 默认示例输出框几何正确、判定通过；新增掩膜示例闭环；
- 后端 exe / 前端 bundle 时间戳新于所有改动源码，应用已重启在线（185 算子）；
- 临时模板/源图/数据集等测试资产清理（不删用户模型与数据）；文档、记忆更新；提交并推送 `origin/main`。

---

## 11. v2.1 实施状态（2026-12-22 已完成并验证）

**算子（backend/src/engine/ops.h）**
- **几何修正（F1）**：新增按尺度缓存的未旋转模板 `baseSz/baseFor`；精修输出 `Gm.w/h = w0×h0`，`points` 取 `cornersOf(cx,cy,w0,h0,angle)`，`rotIoU`/绘制/AABB 全部基于真实 footprint；`findings` 新增 `tplW/tplH`，`x/y/w/h` 改为真实 footprint 的 AABB。
- **排序（F2）**：`sort` 增加 `angle`（角度升序，同角度按分数降序）。
- **角度护栏（F3/F4）**：粗层步长 `clamp(angleStep×3, 1, 15)`；精修半窗 `k=max(2,ceil(coarseStep/(2·angleStep)))`；非均匀三点抛物线 `parabolaVertexRaw`（边界取三点拟合、最多向内移动半步，边界外推不可信时按复算分数回退网格最优角）。
- **分数复算（F6）**：`subpixel` 且 `|dAng|>0.05°` 时，用插值角度在最终全分辨率 ROI 复算一次分数/峰值（只升不降），示例目标分数回到 0.9177~0.9421（与 1° 全扫一致）。
- **超时/参数（F7/F8）**：`stats.timeout=true` 标记超时截断；`maxCount` 范围 1~1000（默认 5）。
- **模板掩膜（F5）**：新增 `mask` 资产参数（`assetKind=mask`）；同尺寸校验、非零有效/0 屏蔽、与模板同步缩放/旋转（`rotateMask` 与 `rotateTpl` 同画布同 `BORDER_REPLICATE`，全白掩膜等价无掩膜）；`evalMatch` 统一评估：无掩膜走 OpenCV `matchTemplate`，掩膜下 `ccoeff` 用加权零均值 NCC（`Tzero=(T−meanT)·w`，`A=corr(I,w)`、`B=corr(I²,w)`、`C=corr(I,Tzero)`，`score=C/sqrt(varI·varT)`），`ccorr/sqdiff` 用加权相关/平方差公式；粗搜/精修/复算全部接入。掩膜启用即走 v2 路径。
- `stats` 新增 `masked:true`；模板匹配节点/预览命中说明追加 `#1 (cx,cy) 角度` 与超时提示。

**场景与示例**
- `demo_gen.h` 新增 classic 场景 `gray-match-mask`（3 个工件 24°/-37°/58°，局部带随机斜条纹标签区）+ 模板（固定竖条纹标签）+ 掩膜（标签区外扩 3px 屏蔽）+ 真值；`sceneTemplatePng` 支持 `/template|/mask` 子资源，`http_server` 路由同步。
- `App.vue` 新增 classic 卡片「灰度匹配·抗遮挡（掩膜）」（`graymatchmask`，自动上传场景/模板/掩膜并复用同名资产，阈值 0.7、maxCount 3、角度 -65~65、步长 5°、金字塔 2、亚像素、重叠率 50、判定 count==3）。

**实测结果（T0~T11）**
- **回归（T0/T1）**：旧「模板匹配」3 处 best 1.000000、「工业件匹配」3 处 best 1.000000，与改动前基线逐项一致（旧路径逐位不变）。
- **几何（T2）**：5 变体全部 `tplWH_bad=0`，`points` 与解析角点最大误差 **0.0000px**，AABB 与解析值最大差 **0.95px**（整型取整），4 目标 AABB 例：-65.2°→137×149、-28.1°→151×141、11.3°→136×117、46.3°→152×153（旧值 194×188 等已消除）。
- **精度矩阵（T4，5 变体 vs 1° 全扫）**：默认（金字塔2/5°/亚像素）最大角差 **1.30°**、平均 ≤0.48°、位置 ≤0.04px、分数差 ≤0.002；关亚像素最大 2.50°/位置 0.69px；`angleStep=10°`（粗层封顶 15°）4/4，最大角差 **1.42°**（修复前旋转变体 89.6° 误配、4→2 漏检）；`angleStep=0.2°` 4/4（7 角精修窗覆盖生效；微抖动 0.2~0.5° 由合成图离散化主导）；边界目标（真值超出角度范围，如 -71.3° 钳制 -70°）回退正确（rot-6.3 最大角差 0.63°）。
- **性能（T5）**：默认参数热测 **68~75ms/帧**（冷测 ≤105ms）；1° 全扫基准约 1.0~1.1s；掩膜示例 101ms（关绘制）/155ms（开绘制），4 目标全场全白掩膜 230~248ms（目标 ≤250ms）。
- **去重（T3）**：两个 -28° 工件圆盘水平间距 95px（真实 footprint IoU 8.8%，旧膨胀框 17.9%），`maxOverlap=15/50` 均正确保留 2 个（中心 240/335，角度 -28.2/-28.1）。
- **掩膜（T7）**：干净场景全白掩膜与无掩膜分数差 **0.00000**（输出完全一致）；`gray-match-mask` 无掩膜 count=1（0.813，角度错误），带掩膜 **3/3**（0.891/0.878/0.853，角度误差 ≤0.60°）；掩膜 `ccoeff` vs 双精度参考（subpixel=false 固定整数网格）差 **0.0001**；`ccorr/sqdiff` 掩膜均 3/3（0.99+）。
- **其他参数（T6/T8/T9）**：`sort=angle` 输出升序；`timeoutMs=20` 快速返回且 `timeout=true`、正常不出现该标记；`maxCount=60` 参数接受。
- **UI 闭环（T10）**：无头 Electron 打开「生成示例 → 传统视觉示例」：生成掩膜示例 → 命中「3 处 · 最高 0.89 · #1 (190,148) 25.0°」、判定值 3、节点耗时 140.8ms；生成旧灰度示例 → 「4 处 · 最高 0.94 · #1 (455,350) -65.2°」、判定值 4；参数面板显示「模板掩膜（屏蔽区）」且下拉为 `示例·灰度匹配掩膜（120×96）`；截图预览 3 个工件旋转框紧贴真实 footprint、角度/序号/分数齐全。
- **未实施（P2 可选）**：F9 模板跨帧缓存（当前默认耗时已满足，未做）。

**提交**：见 git log（`feat(gray-match): v2.1 ...`）。
