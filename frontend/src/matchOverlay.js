// 在预览画布上叠加轮廓匹配结果（旋转框 + 序号 + 相对模板角度）。
// 仅用于前端显示，不写回节点输出；供主预览和节点悬浮窗共用。
export function drawMatchOverlay(g, items, width, height, opts = {}) {
  if (!g || !items || !items.length || !width || !height) return
  const showIndex = opts.showIndex !== false
  const showAngle = opts.showAngle !== false
  const longSide = Math.max(width, height)
  // lineWidth > 0 时与后端「轮廓线宽」一致，0/未设置 = 按图像尺寸自适应
  const lineWidth = Number(opts.lineWidth || 0)
  const lw = lineWidth > 0 ? lineWidth : Math.max(2, Math.min(4, Math.round(longSide / 420)))
  const fontPx = Math.min(30, Math.max(12, Math.round(longSide / 48)))
  g.lineWidth = lw
  g.lineJoin = 'round'
  g.strokeStyle = '#00dc78'
  g.font = `${fontPx}px Consolas, monospace`
  g.textBaseline = 'alphabetic'
  let seq = 0
  for (const it of items) {
    ++seq
    const tplW = Number(it.tplW || 0), tplH = Number(it.tplH || 0)
    if (!(tplW > 0 && tplH > 0)) continue
    const x = Number(it.x || 0), y = Number(it.y || 0)
    const a = Number(it.angle || 0) * Math.PI / 180
    const sx = Number(it.scaleX ?? it.scale ?? 1)
    const sy = Number(it.scaleY ?? it.scale ?? 1)
    const tk = Math.tan(Number(it.skew || 0) * Math.PI / 180)
    const ca = Math.cos(a), sa = Math.sin(a)
    const a00 = ca * sx, a01 = ca * tk * sy - sa * sy
    const a10 = sa * sx, a11 = sa * tk * sy + ca * sy
    const mx = Number(it.modelX ?? tplW / 2), my = Number(it.modelY ?? tplH / 2)
    const local = [
      [-mx, -my], [tplW - 1 - mx, -my],
      [tplW - 1 - mx, tplH - 1 - my], [-mx, tplH - 1 - my]
    ]
    let minX = Infinity, minY = Infinity
    g.beginPath()
    local.forEach(([lx, ly], i) => {
      const px = a00 * lx + a01 * ly + x
      const py = a10 * lx + a11 * ly + y
      if (i === 0) g.moveTo(px, py)
      else g.lineTo(px, py)
      if (px < minX) minX = px
      if (py < minY) minY = py
    })
    g.closePath()
    g.stroke()

    if (!showIndex && !showAngle) continue
    const idx = Number(it.index) > 0 ? Number(it.index) : seq
    const parts = []
    if (showIndex) parts.push(`#${idx}`)
    if (showAngle) parts.push(`${Number(it.angle || 0).toFixed(1)}°`)
    const text = parts.join('  ')
    const tw = g.measureText(text).width
    const tx = Math.max(2, Math.min(minX, width - tw - 6))
    const ty = Math.max(fontPx + 2, Math.min(minY - 4, height - 2))
    g.fillStyle = 'rgba(10,15,22,.72)'
    g.fillRect(tx, ty - fontPx, tw + 6, fontPx + 3)
    g.fillStyle = '#2ff49b'
    g.fillText(text, tx + 3, ty)
  }
}
