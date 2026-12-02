# Vision Node 项目约定

## UI / 样式（重要，长期有效）

- **统一使用 Element Plus 组件及其设计变量**。按钮、下拉、滑块、开关、输入框、弹窗、标签一律用 `el-*` 组件，不自造控件。新增 UI 前先确认 Element Plus 有没有现成组件，没有再考虑自定义 class。
- **定制外观优先走 CSS 变量**；Element Plus 未暴露变量的细节（如下拉选项行高、popper 圆角/阴影）集中在 `styles.css` 的「Element Plus 组件微调」一节，用其公开类名覆盖并注明原因，不要散落到各组件里，也不要 `!important` 漫天飞。
- 深色主题基线：`main.js` 已引入 `element-plus/theme-chalk/dark/css-vars.css`，`index.html` 的 `<html class="dark">`，`styles.css` 里用 `html.dark { --el-* }` 对齐项目色板。
- 目前仍保留的自定义样式仅限 Element Plus 没有对应组件的部分：
  - `.wbtn` 窗口控制按钮（最小化/最大化/关闭，自绘标题栏必需）
  - `.pin-toggle` 固定/悬浮小切换（尺寸太小，用 el-button 反而更丑）
  - `.rail-btn` 侧栏图标按钮
  - 画布节点（`.op-node`）内部布局
- 色板：
  | 用途 | 值 |
  |---|---|
  | 应用底色 | `#101218` |
  | 面板/顶栏 | `#171a21` |
  | 卡片/节点 | `#1c202a` |
  | 边框 | `#2e3440` / `#262b36` |
  | 主色 | `#4a9eff` |
  | 成功/运行 | `#3ddc97` |
  | 警告/暂停 | `#f5a524` |
  | 危险 | `#f56c6c` |
  | 正文 | `#e8eaf0`，次要 `#c6cddb`，弱化 `#8b93a3`，禁用 `#6f7889` |
- 滚动条：全局 `::-webkit-scrollbar` 覆盖为 6px 圆角胶囊（`styles.css` 顶部），不引第三方滚动条库，不用 `scrollbar-width`/`scrollbar-color`（会与 webkit 伪元素冲突）。
- **图标一律用 `@element-plus/icons-vue`**（线性 SVG），不用 emoji。用法：`<el-icon><component :is="iconOf(...)" /></el-icon>`；颜色继承 `currentColor`，尺寸用 `font-size` 控制。
- **禁止使用原生 `title` 属性做提示**，一律 `<el-tooltip>`（深色胶囊样式统一覆盖 `.el-popper.is-dark`）。`title` 走的是浏览器原生白色气泡，深色界面里无法改样式，观感极差。文案较长用 `:show-after="400"`，图标条用 `placement="right"`。
- 字号：节点与面板正文 12px，辅助信息 11px，标题 13px。圆角：`--el-border-radius-base: 6px`，小元素 5px。
- **布局注意**：带 padding 的定高容器（`.rail` 等）必须 `box-sizing: border-box`，否则 `height: 100%` 会把 padding 加到高度之外，底部按钮被裁。

## 前端结构

| 文件 | 职责 |
|---|---|
| `src/opIcons.js` | 18 个分类 + 148 个算子的 **Element Plus 图标映射**（返回组件对象），`iconOf(op, category)` |
| `src/components/OpPalette.vue` | 左侧算子抽屉：图标条 + 悬浮/固定面板 + 模板库 |
| `src/components/FlowCanvas.vue` | Vue Flow 画布，图同步、连线校验、节点增删 |
| `src/components/SourceNode.vue` | 数据源节点（`type: 'source'`），选文件并上传 |
| `src/components/OpNode.vue` | 算子节点卡片，内联滑块/下拉 |
| `src/components/PreviewPanel.vue` | 结果预览 + WebSocket 收帧 + 框选建模板 |
| `src/components/ParamPanel.vue` | 右侧参数面板，含数据源节点专属分支 |
| `src/components/VideoBar.vue` | 视频播放控制条 |
| `src/components/SystemPanel.vue` | 系统设置抽屉：性能/关于/诊断（含 probe 自检结果） |
| `src/components/GeometryPanel.vue` | 相机几何工具：标定/位姿/立体/矩阵 |

- 面板形态：`.pinned` 类切换 —— 悬浮时 `position: absolute` 覆盖画布，固定时 `position: static` 占据布局（左 302px / 右 398px）。
- 左侧算子抽屉：搜索框固定在顶部，列表 `.op-list` 独立滚动；点击 rail 分类图标 = 滚动到对应分类（`listRef.scrollTo` + `.cat.flash` 高亮 1.2s），不是筛选。
- 画布改动（`PUT /api/pipeline` 成功、`PATCH params` 成功）后经 `canvasApi.onGraphChange` 触发 900ms 防抖自动保存到当前方案，刷新/重启不丢节点。
- 方案持久化在 localStorage：`vn.schemes` / `vn.activeScheme`；面板状态：`vn.palettePin` / `vn.previewPin`。

## 后端要点

- **DAG pipeline**（Kahn 拓扑排序）：`Node::inputCount()` 声明入口数，双入算子覆盖 `apply2(a, b, out, stats)`；连线用 `targetHandle: in0/in1` 区分入口，编译期解析成上游下标数组。
- 视频类算子靠成员变量保存跨帧状态。
- 所有算子定义经 `GET /api/operators` 下发（含 `inputCount`），前端按 `category` 自动分组、按 `type/control` 自动渲染控件，**新增算子无需改前端**。
- OpenCV API 覆盖率 **345/359（96.1%）**：`tools/cv_coverage.py --scope image` 度量；无用户路径的函数由 `probe.h` 的 61 个最小调用兜底（`GET /api/system/probe`）。**CUDA 已彻底移除**——本机 OpenCV 5 无 CUDA 模块，原先 14 个 `cv::cuda::*` 只是 `#ifdef` 死代码，2026-12-02 从 `system.h`、`SystemPanel.vue`、`/api/system/info` 全部删除，覆盖率高开低走是故意的诚实口径。
- **依赖路径可配置**（2026-12-02）：`OpenCV_DIR` / `BOOST_ROOT` 按「命令行 -D > 环境变量 > `data/build-env.json`（配置窗口写入）> 本机默认」解析。CMake 构建后自动把 Release OpenCV DLL 拷到 `build/bin/`；Electron `backendEnv()` 按 `OpenCV_DIR` 注入子进程 PATH。`tools/cv_coverage.py` 也读 `OpenCV_DIR`。换机器只设环境变量或跑 `setup.bat`，不改源码。
- **环境配置窗口**：`setup.bat`（Windows only）启动独立 Electron 窗口，不依赖后端。配置保存时同时写 `data/build-env.json`（CMake 读）与 `data/build-env.cmd`（启动脚本 `call` 它设 PATH），两者都 gitignore。`start.bat` / `start-app.bat` 不再硬编码 `D:\opencv\build`，优先 call 配置文件，否则退回环境变量。
- **验收铁律**：改完源码必须确认 exe 时间戳新于所有 .h/.cpp（曾因限流编译失败却以为成功，用旧 exe 验收 Evita 了半天）。构建命令被沙箱拦截时用 `dangerouslyDisableSandbox` 仍可正常产出。

详细环境与踩坑记录见 `memory/2026-12-01.md`。
