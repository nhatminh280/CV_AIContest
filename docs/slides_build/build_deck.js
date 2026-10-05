// Dựng deck 6 slide cho bài toán CV — HCM PTIT AI Contest 2026
// Mạch: Dữ liệu → Phân giải bài toán → Model → Lý do chọn → Kết quả (để trống)
const pptxgen = require("pptxgenjs");
const path = require("path");

const OUT = "/home/mgriffe-work/Desktop/AICONTEST2026/CV_AIContest/docs/Slide_CV_AIContest.pptx";

// ---------- palette (hex, không có #) ----------
const NAVY="1E2761", INK="1A1A2E", WHITE="FFFFFF";
const LIGHT="EEF2FB", LIGHTER="F7F9FD";
const BLUE="2563EB", BLUE_F="E6EEFE";
const GREEN="0E9F6E", GREEN_F="E3F6EE";
const RED="E02424",  RED_F="FCE8E8";
const TEAL="0E7C86", TEAL_F="E2F2F3";
const AMBER="B45309", AMBER_F="FEF3DD", AMBER_B="F59E0B";
const MUTED="5B6472", MUTEDL="9AA0A6", ICE="CADCFC", SUBT="8FA6D9", ARROW="5B6472";
const HEAD="Calibri", BODY="Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
pres.author = "Đội AI26-09 · ITMC_Alpha_version";
pres.company = "HCM PTIT AI Contest 2026";

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name:"title", type:"title", x:0.9, y:2.55, w:11.5, h:1.7,
        fontSize:40, bold:true, color:WHITE, align:"left", valign:"middle", fontFace:HEAD }, text:"" } },
    { placeholder: { options: { name:"subtitle", type:"body", x:0.95, y:4.35, w:10.6, h:1.3,
        fontSize:20, color:ICE, align:"left", valign:"top", fontFace:BODY }, text:"" } },
    { text: { text:"HCM PTIT AI CONTEST 2026    ·    Đội AI26-09 · ITMC_Alpha_version",
        options:{ x:0.95, y:6.75, w:11.5, h:0.4, fontSize:12, color:SUBT, align:"left", fontFace:BODY, isTextBox:true } } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [
    { placeholder: { options: { name:"title", type:"title", x:0.6, y:0.32, w:12.1, h:0.8,
        fontSize:27, bold:true, color:NAVY, align:"left", valign:"middle", fontFace:HEAD }, text:"" } },
    { text: { text:"HCM PTIT AI Contest 2026 · Bài toán CV", options:{ x:0.6, y:7.07, w:8, h:0.33,
        fontSize:10, color:MUTEDL, align:"left", fontFace:BODY, isTextBox:true } } },
  ],
  slideNumber: { x:12.5, y:7.07, w:0.6, h:0.33, fontSize:10, color:MUTEDL, align:"right", fontFace:BODY },
});

// ---------- helpers ----------
const shadow = () => ({ type:"outer", color:"9AA0A6", blur:5, offset:2, angle:90, opacity:0.3 });
function rbox(slide, x,y,w,h, fill, line, lw=1.25, radius=0.08, sh=false){
  const o = { x,y,w,h, fill:{color:fill}, line:{color:line, width:lw}, rectRadius:radius };
  if(sh) o.shadow = shadow();
  slide.addShape(pres.ShapeType.roundRect, o);
}
function boxText(slide, x,y,w,h, runs, align="center"){
  slide.addText(runs, { x,y,w,h, align, valign:"middle", margin:3, fontFace:BODY,
    isTextBox:true, lineSpacingMultiple:0.98 });
}
function vArrow(slide, x,y,len, color=ARROW){
  slide.addShape(pres.ShapeType.line, { x, y, w:0, h:len, line:{ color, width:1.75, endArrowType:"triangle" } });
}
function hArrow(slide, x,y,len, color=ARROW){
  slide.addShape(pres.ShapeType.line, { x, y, w:len, h:0, line:{ color, width:1.75, endArrowType:"triangle" } });
}
function numCircle(slide, x,y,d, color, n){
  slide.addShape(pres.ShapeType.ellipse, { x,y,w:d,h:d, fill:{color} });
  slide.addText(String(n), { x,y,w:d,h:d, align:"center", valign:"middle", color:WHITE, bold:true,
    fontSize:15, fontFace:BODY, isTextBox:true, margin:0 });
}

// =================================================================
// SLIDE 1 — TITLE
// =================================================================
pres.addSection({ title:"Giới thiệu" });
let s = pres.addSlide({ masterName:"TITLE", sectionTitle:"Giới thiệu" });
s.addText("Nhận diện ngôn ngữ ký hiệu tiếng Việt", { placeholder:"title" });
s.addText([
  { text:"Phân loại video  ·  100 lớp  ·  Huấn luyện from scratch", options:{ breakLine:true } },
  { text:"Bài toán Computer Vision", options:{ breakLine:false, color:SUBT, fontSize:16 } },
], { placeholder:"subtitle" });
// motif: 3 "khung hình" → nhãn
const my=1.05;
s.addShape(pres.ShapeType.roundRect, { x:8.55, y:my+0.28, w:1.55, h:1.05, fill:{color:BLUE, transparency:55}, line:{type:"none"}, rectRadius:0.06 });
s.addShape(pres.ShapeType.roundRect, { x:8.95, y:my+0.14, w:1.55, h:1.05, fill:{color:TEAL, transparency:40}, line:{type:"none"}, rectRadius:0.06 });
s.addShape(pres.ShapeType.roundRect, { x:9.35, y:my,      w:1.55, h:1.05, fill:{color:ICE,  transparency:15}, line:{type:"none"}, rectRadius:0.06 });
s.addText("video", { x:9.35, y:my, w:1.55, h:1.05, align:"center", valign:"middle", color:NAVY, bold:true, fontSize:13, fontFace:BODY, isTextBox:true, margin:0 });
hArrow(s, 11.0, my+0.52, 0.55, ICE);
s.addShape(pres.ShapeType.ellipse, { x:11.7, y:my+0.07, w:0.95, h:0.95, fill:{color:GREEN} });
s.addText("1/100", { x:11.7, y:my+0.07, w:0.95, h:0.95, align:"center", valign:"middle", color:WHITE, bold:true, fontSize:13, fontFace:BODY, isTextBox:true, margin:0 });
s.addNotes("Chào giám khảo. Bài toán: phân loại video ngôn ngữ ký hiệu tiếng Việt — 1 video ngắn → 1 trong 100 lớp. Chấm bằng Macro-F1, bắt buộc train from scratch (cấm pretrained, cấm dữ liệu ngoài).");

// =================================================================
// SLIDE 2 — BÀI TOÁN
// =================================================================
s = pres.addSlide({ masterName:"CONTENT", sectionTitle:"Giới thiệu" });
s.addText("Bài toán", { placeholder:"title" });
// flow input -> model -> output
const fy=1.55;
rbox(s, 0.9, fy, 3.0, 1.05, BLUE_F, BLUE, 1.25, 0.08, true);
boxText(s, 0.9, fy, 3.0, 1.05, [
  { text:"Video ngắn .mp4", options:{ bold:true, fontSize:16, color:NAVY, breakLine:true } },
  { text:"1 lượt thực hiện ký hiệu tay", options:{ fontSize:12, color:MUTED } },
]);
hArrow(s, 4.05, fy+0.52, 0.9);
rbox(s, 5.1, fy, 3.1, 1.05, NAVY, NAVY, 1.25, 0.08, true);
boxText(s, 5.1, fy, 3.1, 1.05, [
  { text:"MÔ HÌNH", options:{ bold:true, fontSize:16, color:WHITE, breakLine:true } },
  { text:"CNN + BiRNN (train from scratch)", options:{ fontSize:12, color:ICE } },
]);
hArrow(s, 8.35, fy+0.52, 0.9);
rbox(s, 9.4, fy, 3.0, 1.05, GREEN_F, GREEN, 1.25, 0.08, true);
boxText(s, 9.4, fy, 3.0, 1.05, [
  { text:"1 trong 100 lớp", options:{ bold:true, fontSize:16, color:"0B7A54", breakLine:true } },
  { text:"nhãn ký hiệu tiếng Việt", options:{ fontSize:12, color:MUTED } },
]);
// 3 constraint cards
const cy=3.25, cw=3.85, ch=2.4;
const cards=[
  { x:0.9,  f:BLUE_F,  b:BLUE,  t:"100 lớp", d:"Nhận diện ngôn ngữ ký hiệu tiếng Việt, đọc nhãn tự động từ cấu trúc thư mục (không hard-code)." , tc:NAVY},
  { x:4.95, f:AMBER_F, b:AMBER_B, t:"Macro-F1", d:"Trung bình F1 đều trên cả 100 lớp → rất nhạy với lớp thiểu số. Đây là kim chỉ nam thiết kế.", tc:AMBER},
  { x:9.0,  f:RED_F,   b:RED,   t:"Train from scratch", d:"pretrained = False, không dùng dữ liệu ngoài. Mọi trọng số khởi tạo ngẫu nhiên.", tc:"B91C1C"},
];
cards.forEach(c=>{
  rbox(s, c.x, cy, cw, ch, c.f, c.b, 1.25, 0.1, true);
  s.addText(c.t, { x:c.x+0.25, y:cy+0.25, w:cw-0.5, h:0.6, align:"left", valign:"middle",
    bold:true, fontSize:21, color:c.tc, fontFace:HEAD, isTextBox:true, margin:0 });
  s.addText(c.d, { x:c.x+0.25, y:cy+0.95, w:cw-0.5, h:1.25, align:"left", valign:"top",
    fontSize:13.5, color:INK, fontFace:BODY, isTextBox:true, margin:0, lineSpacingMultiple:1.02 });
});
s.addNotes("Input là video ngắn quay một ký hiệu, output là một trong 100 lớp. Ba ràng buộc chi phối toàn bộ thiết kế: 100 lớp, chấm Macro-F1 (nhạy lớp thiểu số), và train from scratch.");

// =================================================================
// SLIDE 3 — DỮ LIỆU (funnel + leakage)
// =================================================================
pres.addSection({ title:"Dữ liệu" });
s = pres.addSlide({ masterName:"CONTENT", sectionTitle:"Dữ liệu" });
s.addText("Dữ liệu — audit trước, train sau", { placeholder:"title" });
// left funnel
rbox(s, 1.3, 1.5, 3.1, 0.85, BLUE_F, BLUE, 1.25, 0.08, true);
boxText(s, 1.3, 1.5, 3.1, 0.85, [
  { text:"DỮ LIỆU GỐC", options:{ bold:true, fontSize:14, color:NAVY, breakLine:true } },
  { text:"3.875 video · 100 lớp", options:{ fontSize:12, color:MUTED } },
]);
vArrow(s, 2.85, 2.35, 0.7);
s.addText("băm nội dung → so byte-for-byte", { x:3.0, y:2.45, w:2.3, h:0.5, align:"left", valign:"middle",
  italic:true, fontSize:10.5, color:MUTED, fontFace:BODY, isTextBox:true, margin:0 });
rbox(s, 1.3, 3.1, 3.1, 1.0, GREEN_F, GREEN, 1.25, 0.08, true);
boxText(s, 1.3, 3.1, 3.1, 1.0, [
  { text:"DỮ LIỆU SẠCH", options:{ bold:true, fontSize:14, color:"0B7A54", breakLine:true } },
  { text:"2.776 video duy nhất", options:{ fontSize:12, color:INK, breakLine:true } },
  { text:"mất cân bằng ~10× (5 → 51/lớp)", options:{ fontSize:10.5, color:MUTED } },
]);
vArrow(s, 2.85, 4.1, 0.65);
s.addText("stratified split 80/20 · seed 42", { x:3.0, y:4.18, w:2.3, h:0.5, align:"left", valign:"middle",
  italic:true, fontSize:10.5, color:MUTED, fontFace:BODY, isTextBox:true, margin:0 });
// bus to train/val
s.addShape(pres.ShapeType.line, { x:1.95, y:4.78, w:1.8, h:0, line:{ color:ARROW, width:1.75 } });
vArrow(s, 1.95, 4.78, 0.28); vArrow(s, 3.75, 4.78, 0.28);
rbox(s, 1.2, 5.08, 1.5, 0.95, BLUE_F, BLUE, 1.1, 0.08);
boxText(s, 1.2, 5.08, 1.5, 0.95, [
  { text:"TRAIN", options:{ bold:true, fontSize:13, color:NAVY, breakLine:true } },
  { text:"80%", options:{ bold:true, fontSize:14, color:BLUE, breakLine:true } },
  { text:"≈ 2.221", options:{ fontSize:10.5, color:MUTED } },
]);
rbox(s, 3.0, 5.08, 1.5, 0.95, TEAL_F, TEAL, 1.1, 0.08);
boxText(s, 3.0, 5.08, 1.5, 0.95, [
  { text:"VALIDATION", options:{ bold:true, fontSize:11.5, color:"0A5C64", breakLine:true } },
  { text:"20%", options:{ bold:true, fontSize:14, color:TEAL, breakLine:true } },
  { text:"≈ 555", options:{ fontSize:10.5, color:MUTED } },
]);
// right: red dup box (branch from box goc)
hArrow(s, 4.4, 1.92, 0.75, RED);
rbox(s, 5.2, 1.5, 7.6, 0.9, RED_F, RED, 1.25, 0.1, true);
s.addText([
  { text:"−1.099 file trùng lặp (~28%)  ", options:{ bold:true, fontSize:16, color:"B91C1C" } },
  { text:"bản sao y hệt (byte-for-byte)  →  LOẠI BỎ", options:{ fontSize:13, color:"B91C1C" } },
], { x:5.45, y:1.5, w:7.2, h:0.9, align:"left", valign:"middle", fontFace:BODY, isTextBox:true, margin:0 });
// callout
rbox(s, 5.2, 2.7, 7.6, 2.2, AMBER_F, AMBER_B, 1.25, 0.1, true);
s.addText("Vì sao phải dedup TRƯỚC khi chia tập?", { x:5.5, y:2.85, w:7.0, h:0.5, align:"left", valign:"middle",
  bold:true, fontSize:17, color:AMBER, fontFace:HEAD, isTextBox:true, margin:0 });
s.addText([
  { text:"Chia tập trước khi khử trùng → video gốc và bản sao y hệt có thể rơi về hai phía train / validation.", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"Model “nhìn thấy trước” mẫu validation.", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"→  DATA LEAKAGE: Macro-F1 trên validation bị thổi phồng ảo.", options:{ bold:true, color:"B91C1C", breakLine:false } },
], { x:5.55, y:3.4, w:7.0, h:1.4, align:"left", valign:"top", fontSize:13.5, color:INK, fontFace:BODY, isTextBox:true, margin:0, lineSpacingMultiple:1.0 });
// bottom key banner
rbox(s, 1.2, 6.15, 11.6, 0.62, LIGHT, "D6E0F5", 1.0, 0.08);
s.addText([
  { text:"Chốt: ", options:{ bold:true, color:NAVY } },
  { text:"khử trùng theo content-hash (blake2b) ", options:{ bold:true, color:"0B7A54" } },
  { text:"TRƯỚC khi chia tập → số liệu validation đáng tin cậy, không tự lừa mình.", options:{ color:INK } },
], { x:1.45, y:6.15, w:11.1, h:0.62, align:"left", valign:"middle", fontSize:13, fontFace:BODY, isTextBox:true, margin:0 });
s.addNotes("Việc đầu tiên nhóm làm là audit, không phải train. Phát hiện quan trọng nhất: ~1.099 file (28%) là bản sao byte-for-byte, xác minh bằng băm nội dung. Nếu split trước khi khử trùng sẽ bị data leakage, F1 ảo. Nhóm dedup trước split; sau đó lộ ra data rất ít (2.776) và mất cân bằng ~10×.");

// =================================================================
// SLIDE 4 — TỪ DỮ LIỆU ĐẾN KIẾN TRÚC
// =================================================================
pres.addSection({ title:"Mô hình" });
s = pres.addSlide({ masterName:"CONTENT", sectionTitle:"Mô hình" });
s.addText("Từ dữ liệu đến kiến trúc", { placeholder:"title" });
s.addText("Đặc điểm dữ liệu → quyết định thiết kế", { x:0.6, y:1.35, w:6.0, h:0.45, align:"left", valign:"middle",
  bold:true, fontSize:16, color:NAVY, fontFace:HEAD, isTextBox:true, margin:0 });
const rows=[
  { c:BLUE,  t:"Dữ liệu ít + train from scratch", d:"→ model nhẹ + augmentation mạnh + regularize" },
  { c:GREEN, t:"Mất cân bằng + chấm Macro-F1",    d:"→ class-weight + WeightedSampler + stratified split" },
  { c:TEAL,  t:"Video = chuỗi thời gian",         d:"→ cần khối BiRNN mô hình hoá chuyển động" },
  { c:RED,   t:"~1/3 file trùng lặp",             d:"→ dedup theo content-hash trước khi split" },
];
let ry=1.95;
rows.forEach((r,i)=>{
  numCircle(s, 0.6, ry, 0.5, r.c, i+1);
  s.addText([
    { text:r.t+"  ", options:{ bold:true, color:INK } },
    { text:r.d, options:{ color:MUTED } },
  ], { x:1.25, y:ry-0.06, w:5.25, h:0.62, align:"left", valign:"middle", fontSize:13, fontFace:BODY, isTextBox:true, margin:0, lineSpacingMultiple:0.98 });
  ry+=0.82;
});
// vertical divider (subtle) — allowed as separator between two content regions? use faint line
s.addShape(pres.ShapeType.line, { x:6.75, y:1.5, w:0, h:4.9, line:{ color:"E2E8F4", width:1 } });
// right pipeline
s.addText("Kiến trúc: CNN (không gian) + BiRNN (thời gian)", { x:7.0, y:1.35, w:5.9, h:0.45, align:"left", valign:"middle",
  bold:true, fontSize:16, color:NAVY, fontFace:HEAD, isTextBox:true, margin:0 });
const pipe=[
  { t:"Video .mp4", f:LIGHT, b:"C9D4EA", tc:INK },
  { t:"Lấy mẫu đều T khung hình (16 / 24)", f:LIGHT, b:"C9D4EA", tc:INK },
  { t:"ResNet 2D (18/34) · weights=None  →  [T, D]", f:BLUE_F, b:BLUE, tc:NAVY },
  { t:"BiGRU / BiLSTM · hidden = 256", f:TEAL_F, b:TEAL, tc:"0A5C64" },
  { t:"Pooling: concat(mean, max)  →  1024 chiều", f:GREEN_F, b:GREEN, tc:"0B7A54" },
  { t:"Dropout + Linear  →  100 lớp", f:NAVY, b:NAVY, tc:WHITE },
];
let py=1.95; const pH=0.55, pGap=0.22, pX=7.35, pW=5.45;
pipe.forEach((p,i)=>{
  rbox(s, pX, py, pW, pH, p.f, p.b, 1.1, 0.07);
  s.addText(p.t, { x:pX+0.15, y:py, w:pW-0.3, h:pH, align:"center", valign:"middle",
    bold:(i>=2), fontSize:12.5, color:p.tc, fontFace:BODY, isTextBox:true, margin:0 });
  if(i<pipe.length-1) vArrow(s, pX+pW/2, py+pH, pGap);
  py+=pH+pGap;
});
s.addNotes("Từ chân dung dữ liệu suy ra 4 quyết định thiết kế (cột trái), dẫn thẳng tới kiến trúc hai nửa: ResNet nhìn từng khung hình (không gian), BiRNN hiểu cả chuỗi (thời gian), gộp bằng mean+max pooling rồi phân loại 100 lớp.");

// =================================================================
// SLIDE 5 — VÌ SAO CHỌN MÔ HÌNH NÀY
// =================================================================
s = pres.addSlide({ masterName:"CONTENT", sectionTitle:"Mô hình" });
s.addText("Vì sao chọn mô hình này?", { placeholder:"title" });
const wcards=[
  { x:0.6,  f:BLUE_F,  b:BLUE,  n:1, nc:BLUE,  t:"CNN 2D + RNN,\nkhông 3D-CNN", d:[
      "Ít tham số hơn → ít overfit khi data nhỏ + train from scratch.",
      "Train & debug nhanh, dễ kiểm soát trong thời gian thi." ] },
  { x:4.75, f:AMBER_F, b:AMBER_B, n:2, nc:AMBER_B, t:"Tắt lật ngang\n(horizontal flip)", d:[
      "Ký hiệu tay CÓ HƯỚNG — lật ngang có thể đổi nghĩa → sai nhãn.",
      "Hiểu biết domain thắng thói quen augmentation." ] },
  { x:8.9,  f:GREEN_F, b:GREEN, n:3, nc:GREEN, t:"2 model đa dạng\n→ Ensemble", d:[
      "R18+BiGRU (T=16) · R34+BiLSTM (T=24): lỗi khác nhau.",
      "Trung bình logits, trọng số theo Macro-F1 validation." ] },
];
const wcw=3.8, wch=3.3, wcy=1.6;
wcards.forEach(c=>{
  rbox(s, c.x, wcy, wcw, wch, c.f, c.b, 1.25, 0.1, true);
  numCircle(s, c.x+0.3, wcy+0.3, 0.55, c.nc, c.n);
  s.addText(c.t, { x:c.x+1.0, y:wcy+0.28, w:wcw-1.2, h:0.9, align:"left", valign:"middle",
    bold:true, fontSize:16.5, color:INK, fontFace:HEAD, isTextBox:true, margin:0, lineSpacingMultiple:0.95 });
  s.addText(c.d.map((line,i)=>({ text:line, options:{ bullet:{indent:13}, breakLine:true, paraSpaceAfter:8 } })),
    { x:c.x+0.3, y:wcy+1.35, w:wcw-0.6, h:1.8, align:"left", valign:"top",
      fontSize:13, color:INK, fontFace:BODY, isTextBox:true, margin:0, lineSpacingMultiple:1.0 });
});
// bottom training-technique panel
rbox(s, 0.6, 5.25, 12.1, 1.15, NAVY, NAVY, 1.0, 0.1);
s.addText([
  { text:"Kỹ thuật huấn luyện  ", options:{ bold:true, fontSize:15, color:WHITE, breakLine:true } },
  { text:"Class-weighted loss · WeightedRandomSampler · Label smoothing · EMA · AMP · Cosine LR · TTA 3 góc thời gian  +  🔁 Warm-start fine-tune (chu kỳ LR mới sau hội tụ, không resume thô)",
    options:{ fontSize:13, color:ICE } },
], { x:0.95, y:5.25, w:11.5, h:1.15, align:"left", valign:"middle", fontFace:BODY, isTextBox:true, margin:3, lineSpacingMultiple:1.05 });
s.addNotes("Ba lý do cốt lõi: (1) CNN2D+RNN thay vì 3D-CNN để tránh overfit khi data ít; (2) chủ động tắt flip vì ký hiệu có hướng — đây là hiểu biết domain; (3) hai model khác nhau để ensemble logits trọng số theo F1. Mọi kỹ thuật huấn luyện đều nhắm vào Macro-F1.");

// =================================================================
// SLIDE 6 — KẾT QUẢ (để trống) & KẾT LUẬN
// =================================================================
pres.addSection({ title:"Kết quả" });
s = pres.addSlide({ masterName:"CONTENT", sectionTitle:"Kết quả" });
s.addText("Kết quả & Kết luận", { placeholder:"title" });
s.addText("Kết quả thực nghiệm", { x:0.6, y:1.35, w:6.5, h:0.4, align:"left", valign:"middle",
  bold:true, fontSize:16, color:NAVY, fontFace:HEAD, isTextBox:true, margin:0 });
const hdr = (t)=>({ text:t, options:{ bold:true, color:WHITE, fill:{color:NAVY}, align:"center", valign:"middle", fontSize:12.5 } });
const cellL = (t)=>({ text:t, options:{ align:"left", valign:"middle", fontSize:12, color:INK, fill:{color:WHITE} } });
const cellN = (t, hi)=>({ text:t, options:{ align:"center", valign:"middle", fontSize:12.5, bold:!!hi, color: hi?GREEN:INK, fill:{color: hi?GREEN_F:LIGHTER} } });
const trows = [
  [ hdr("Mô hình"), hdr("Train gốc"), hdr("Sau fine-tune") ],
  [ cellL("Run 1 · ResNet18 + BiGRU (T=16)"), cellN("0.6648"), cellN("0.7315", true) ],
  [ cellL("Run 2 · ResNet34 + BiLSTM (T=24)"), cellN("0.7021"), cellN("0.7162", true) ],
  [ cellL("Ensemble · weighted logits (bản fine-tune)"), cellN("—"), cellN("nộp chính thức", true) ],
];
s.addTable(trows, { x:0.6, y:1.85, w:6.6, colW:[3.3,1.65,1.65], rowH:[0.5,0.62,0.62,0.62],
  border:{ type:"solid", color:"C9D4EA", pt:1 }, fontFace:BODY, autoPage:false });
s.addText("Số liệu đã chốt. Chỉ số: Val Macro-F1 trên 556 video validation (dedup, stratified split).",
  { x:0.6, y:4.4, w:6.6, h:0.5, align:"left", valign:"top", italic:true, fontSize:11.5, color:MUTED, fontFace:BODY, isTextBox:true, margin:0 });
// right: conclusion
s.addShape(pres.ShapeType.line, { x:7.45, y:1.5, w:0, h:3.9, line:{ color:"E2E8F4", width:1 } });
s.addText("Kết luận", { x:7.7, y:1.35, w:5.0, h:0.4, align:"left", valign:"middle",
  bold:true, fontSize:16, color:NAVY, fontFace:HEAD, isTextBox:true, margin:0 });
s.addText([
  { text:"Bắt đầu từ dữ liệu: phát hiện & loại 1.099 bản sao → tránh data leakage.", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"Thiết kế bám đặc điểm dữ liệu + ngữ nghĩa domain (tắt flip).", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"Tối ưu đúng Macro-F1: cân bằng lớp ở cả loss và sampler.", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"Tự phát hiện & sửa lỗi chọn nhầm checkpoint suy luận — luôn kiểm chứng bằng số liệu.", options:{ bullet:{indent:14}, breakLine:false } },
], { x:7.7, y:1.85, w:5.1, h:2.1, align:"left", valign:"top", fontSize:13, color:INK, fontFace:BODY, isTextBox:true, margin:0, lineSpacingMultiple:1.0 });
s.addText("Hướng mở rộng", { x:7.7, y:3.95, w:5.0, h:0.4, align:"left", valign:"middle",
  bold:true, fontSize:14, color:NAVY, fontFace:HEAD, isTextBox:true, margin:0 });
s.addText([
  { text:"3D-CNN (R3D) train from scratch.", options:{ bullet:{indent:14}, breakLine:true, paraSpaceAfter:7 } },
  { text:"Nhánh landmark bàn tay (MediaPipe) + Transformer.", options:{ bullet:{indent:14}, breakLine:false } },
], { x:7.7, y:4.4, w:5.1, h:1.0, align:"left", valign:"top", fontSize:13, color:INK, fontFace:BODY, isTextBox:true, margin:0 });
// tagline bar
rbox(s, 0.6, 5.95, 12.1, 0.8, NAVY, NAVY, 1.0, 0.1);
s.addText("“Chúng em bắt đầu từ dữ liệu, không từ model.”", { x:0.6, y:5.95, w:12.1, h:0.8,
  align:"center", valign:"middle", italic:true, bold:true, fontSize:17, color:WHITE, fontFace:HEAD, isTextBox:true, margin:0 });
s.addNotes("Số liệu ĐÃ CHỐT: Run1 0.6648→0.7315 sau fine-tune, Run2 0.7021→0.7162. Ensemble (bản fine-tune) là bài nộp chính thức. Nhắc ngắn gọn việc tự phát hiện & sửa lỗi chọn nhầm checkpoint EMA — chi tiết để dành cho Q&A (xem NOI_DUNG_CHI_TIET_CV.md). Tổng kết: bắt đầu từ dữ liệu (dedup, chống leakage), thiết kế bám dữ liệu & domain, tối ưu đúng Macro-F1, luôn kiểm chứng số liệu. Hướng mở rộng: R3D và landmark MediaPipe. Cảm ơn và sẵn sàng nhận câu hỏi.");

// ---------- write ----------
pres.writeFile({ fileName: OUT }).then(f=>console.log("WROTE", f)).catch(e=>{ console.error(e); process.exit(1); });
