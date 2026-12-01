// 用法: node tools/ws_test.js [输出文件]
// 连上 /ws，收第一帧二进制（20B 头 + JPEG）与紧随其后的统计文本
const fs = require('fs');

const out = process.argv[2] || 'frame_test.jpg';
const ws = new WebSocket('ws://127.0.0.1:8848/ws');
ws.binaryType = 'arraybuffer';

let gotBinary = false;
const timer = setTimeout(() => {
  if (!gotBinary) { console.log('TIMEOUT: 5s 内未收到帧（是否已加载图像？）'); process.exit(1); }
}, 5000);

ws.onopen = () => console.log('WS 已连接');

ws.onmessage = ev => {
  if (typeof ev.data === 'string') {
    const s = JSON.parse(ev.data);
    console.log(`STATS frame=${s.frameId} ${s.width}x${s.height} total=${s.totalMs.toFixed(1)}ms jpeg=${s.jpegBytes}B`);
    if (gotBinary) { setTimeout(() => process.exit(gotBinary ? 0 : 1), 50); }
    return;
  }
  const b = ev.data;
  const dv = new DataView(b);
  const magic = dv.getUint32(0, true).toString(16);
  const w = dv.getUint16(8, true), h = dv.getUint16(10, true);
  const len = dv.getUint32(16, true);
  const jpg = Buffer.from(b.slice(20, 20 + len));
  fs.writeFileSync(out, jpg);
  gotBinary = true;
  clearTimeout(timer);
  console.log(`BINARY ${b.byteLength}B magic=0x${magic} ${w}x${h} jpeg=${len}B -> ${out}`);
  console.log(`JPEG 头: ${jpg[0].toString(16)} ${jpg[1].toString(16)} (应为 ff d8)`);
  setTimeout(() => { ws.close(); process.exit(0); }, 200);
};

ws.onerror = e => { console.log('WS 错误', e.message || ''); process.exit(1); };
