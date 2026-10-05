# Kịch bản thuyết trình — Bài toán CV (~5 phút)
### Nhận diện ngôn ngữ ký hiệu tiếng Việt — HCM PTIT AI Contest 2026
**Đội AI26-09 · ITMC_Alpha_version**

---

> **Cách dùng file này:** mỗi slide gồm 2 phần — **[SLIDE]** là nội dung chữ/hình chiếu lên màn hình (ngắn gọn, ít chữ), **[NÓI]** là lời thuyết trình đọc/diễn theo. Tổng thời lượng mục tiêu **~5:00**. Mạch trình bày: **Dữ liệu → Phân giải bài toán → Mô hình → Lý do chọn mô hình → Kết quả**.
>
> **Số liệu đã CHỐT** — cả 2 model đã train xong + fine-tune xong, ensemble đã ghép. Slide 7 dùng số thật.

---

## SLIDE 1 — Bài toán (0:00 – 0:25)

**[SLIDE]**
- **Nhận diện ngôn ngữ ký hiệu tiếng Việt từ video**
- Input: 1 video ngắn `.mp4` quay 1 ký hiệu tay → Output: 1 trong **100 lớp**
- Chấm điểm: **Macro-F1** · Ràng buộc: **train from scratch** (`pretrained=False`), không dùng dữ liệu ngoài

**[NÓI]**
> "Bài toán của nhóm em là phân loại video ngôn ngữ ký hiệu tiếng Việt: đầu vào là một video ngắn quay một ký hiệu tay, hệ thống phải trả về đúng một trong một trăm lớp. Điểm được chấm bằng Macro-F1 — tức trung bình F1 của cả trăm lớp, coi mọi lớp quan trọng như nhau. Ràng buộc then chốt của đề: cấm dùng mô hình pretrained, cấm dữ liệu ngoài — mọi thứ phải huấn luyện từ đầu. Chính hai yếu tố này — *Macro-F1* và *train from scratch* — chi phối toàn bộ các quyết định thiết kế mà em trình bày sau đây."

---

## SLIDE 2 — Dữ liệu: việc đầu tiên là audit, không phải train (0:25 – 1:30) ⭐

**[SLIDE]**
- 100 lớp · **3.875** file train gốc
- 🔍 Phát hiện: **1.099 file (~28%)** là **bản sao y hệt** (byte-for-byte) của video khác cùng lớp
- → Chỉ còn **2.776** video thật · mất cân bằng **~10×** (5 → 51 mẫu/lớp)
- ⚠️ Nếu không khử trùng *trước khi* chia tập → **rò rỉ dữ liệu**, Macro-F1 ảo

**[NÓI]**
> "Trước khi train, nhóm em audit dữ liệu — và đây là phát hiện quan trọng nhất của cả bài. Trong gần bốn nghìn file train, có tới một nghìn linh chín file — khoảng hai mươi tám phần trăm — là **bản sao y hệt** của video khác trong cùng lớp, chỉ đổi tên thêm hậu tố `_1`, `_2`. Em xác minh bằng so sánh băm nội dung từng byte, không phải đoán.
>
> Vì sao điều này nguy hiểm? Nếu cứ thế chia train/validation, video gốc rơi vào tập train còn bản sao của nó rơi vào validation — model coi như đã *nhìn thấy đáp án*. Macro-F1 trên validation sẽ bị thổi phồng, và nhóm sẽ *tưởng* mình mạnh hơn thực tế rồi ra private test là vỡ. Nên nhóm **khử trùng theo nội dung trước khi chia tập** — chỉ còn hai nghìn bảy trăm bảy sáu video thật. Sau khử trùng mới lộ ra dữ liệu rất ít và mất cân bằng tới mười lần: lớp ít nhất chỉ năm mẫu, lớp nhiều nhất năm mươi mốt."

---

## SLIDE 3 — Phân giải bài toán: đặc điểm dữ liệu → quyết định thiết kế (1:30 – 2:15)

**[SLIDE]** *(bảng 2 cột)*

| Đặc điểm dữ liệu | Quyết định thiết kế |
|---|---|
| Dữ liệu nhỏ + train from scratch | Model **nhẹ** + augmentation **mạnh** + regularize |
| Mất cân bằng + chấm Macro-F1 | Class-weighted loss + WeightedSampler + stratified split |
| Video = **chuỗi thời gian** | Cần khối mô hình hoá thời gian (RNN) |
| ~1/3 file trùng lặp | Dedup theo content-hash **trước** khi split |

**[NÓI]**
> "Từ chân dung dữ liệu đó, bài toán tự phân giải thành bốn yêu cầu thiết kế. Một: dữ liệu ít mà train from scratch thì model lớn sẽ overfit ngay — nên phải chọn model *nhẹ*, bù lại bằng augmentation mạnh và regularization. Hai: mất cân bằng cộng với chấm Macro-F1 — vốn cực nhạy với lớp thiểu số — buộc phải xử lý cân bằng lớp ở cả hàm loss lẫn khâu lấy mẫu. Ba: video là chuỗi hình theo thời gian, ký hiệu nằm ở *chuyển động* chứ không chỉ một khung hình, nên cần một khối học quan hệ thời gian. Bốn: như đã nói, phải khử trùng trước khi chia tập. Bốn yêu cầu này dẫn thẳng đến kiến trúc ở slide tiếp theo."

---

## SLIDE 4 — Mô hình: CNN (không gian) + BiRNN (thời gian) (2:15 – 3:10)

**[SLIDE]** *(sơ đồ pipeline — mũi tên dọc)*
```
Video .mp4
   ↓  lấy mẫu đều T khung hình (16 / 24)
   ↓  augmentation (crop, color, blur, erasing — KHÔNG lật ngang)
ResNet 2D (18/34), weights=None   → đặc trưng từng khung hình [T, D]
   ↓
BiGRU / BiLSTM (hidden=256)       → mô hình hoá chuỗi thời gian
   ↓
Pooling = concat(mean, max)       → vector 1024 chiều
   ↓
Dropout + Linear(1024 → 100)      → nhãn ký hiệu
```

**[NÓI]**
> "Kiến trúc gồm hai nửa rõ ràng. Nửa *không gian*: mỗi video được lấy mẫu đều một số khung hình, từng khung đi qua một mạng ResNet khởi tạo ngẫu nhiên để trích đặc trưng — ta được một chuỗi vector đặc trưng theo thời gian. Nửa *thời gian*: chuỗi này đưa qua một RNN hai chiều — BiGRU hoặc BiLSTM — để học quan hệ trước-sau giữa các khung, tức là học *chuyển động* của ký hiệu. Cuối cùng, nhóm gộp toàn chuỗi bằng cách nối mean-pooling với max-pooling — vừa giữ xu hướng chung vừa giữ khoảnh khắc đặc trưng nhất — rồi qua dropout và một lớp tuyến tính ra một trăm lớp. Nói gọn: **ResNet nhìn từng hình, BiRNN hiểu cả chuỗi.**"

---

## SLIDE 5 — Vì sao chọn mô hình này? (3:10 – 4:05) ⭐

**[SLIDE]**
- **CNN 2D + RNN** thay vì **3D-CNN (R3D)**: ít tham số hơn → ít overfit khi data nhỏ + from scratch; train/debug nhanh hơn trong thời gian giới hạn
- **Tắt lật ngang (flip)**: ký hiệu tay *có hướng* — lật ngang có thể đổi nghĩa (vi phạm ngữ nghĩa domain)
- **2 mô hình khác kiến trúc** (R18+BiGRU, T=16 · R34+BiLSTM, T=24): tạo **diversity thật** để ensemble mạnh hơn

**[NÓI]**
> "Đây là phần lý do chọn. Thứ nhất, vì sao không dùng 3D-CNN như R3D — vốn là lựa chọn 'sách giáo khoa' cho video? Vì 3D-CNN nhiều tham số hơn hẳn, mà train from scratch trên dữ liệu ít thì nó overfit rất nhanh và khó debug trong thời gian thi. CNN hai chiều cộng RNN nhẹ hơn, ổn định hơn, và vẫn tách bạch rõ hai yếu tố không gian — thời gian. Thứ hai, nhóm *chủ động tắt phép lật ngang* — một augmentation mặc định ai cũng bật. Lý do: ký hiệu tay có tính hướng, lật trái–phải có thể biến ký hiệu này thành ký hiệu khác, tức là làm *sai nhãn*. Đây là chỗ hiểu biết về domain quan trọng hơn thói quen kỹ thuật. Thứ ba, nhóm train *hai* model khác nhau cả backbone, cả loại RNN, cả số khung hình — không phải để chạy hai lần cho vui, mà để chúng mắc lỗi *khác nhau*; khi ghép lại (ensemble) chúng bù khuyết cho nhau."

---

## SLIDE 6 — Huấn luyện & Ensemble (4:05 – 4:40)

**[SLIDE]**
- Chống mất cân bằng: **class-weighted CrossEntropy + Label Smoothing + WeightedRandomSampler**
- Ổn định & tổng quát hoá: **AdamW + Cosine LR + EMA + AMP + grad clipping**
- Suy luận: **TTA** 3 góc nhìn thời gian (đầu/giữa/cuối), trung bình logits
- 🔁 **Warm-start fine-tune**: sau khi hội tụ, nạp lại trọng số tốt nhất + chu kỳ Cosine LR **mới** (không resume thô) → cả 2 model cải thiện thêm đáng kể
- Ensemble: trung bình logits **có trọng số theo Macro-F1** của từng model
  `score = w₁·logits₁ + w₂·logits₂`, `wᵢ ∝ val_macro_f1ᵢ`

**[NÓI]**
> "Về huấn luyện, nhóm dồn mọi kỹ thuật vào đúng mục tiêu Macro-F1: loss có trọng số theo lớp, label smoothing, lấy mẫu cân bằng, cộng EMA và mixed precision để ổn định. Khi suy luận, dùng Test-Time Augmentation ba lát thời gian rồi trung bình kết quả. Sau khi mỗi model hội tụ, nhóm **warm-start fine-tune thêm** — nạp lại trọng số tốt nhất và khởi tạo một chu kỳ learning-rate mới thay vì resume thô — giúp cả hai model cải thiện thêm đáng kể. Cuối cùng, ensemble bằng **trung bình logits có trọng số theo điểm validation**, không chia đều, để model mạnh được tin nhiều hơn."

---

## SLIDE 7 — Kết quả & Kết luận (4:40 – 5:00)

**[SLIDE]** *(số liệu CHỐT — đã hoàn tất toàn bộ)*

| Mô hình | Train gốc | Sau warm-start fine-tune |
|---|---|---|
| Run 1 — ResNet18 + BiGRU, T=16 | 0.6648 | **0.7315** 🏆 |
| Run 2 — ResNet34 + BiLSTM, T=24 | 0.7021 | **0.7162** |
| **Ensemble (weighted logits, bản fine-tune)** | | **nộp chính thức** |

- Từ ~0.001 (đoán bừa trên 100 lớp) → **0.73+** sau fine-tune, **hoàn toàn train from scratch**
- 🐛 Phát hiện & tự sửa 1 lỗi thực tế: pipeline suy luận từng lỡ chọn nhầm checkpoint EMA chưa hội tụ thay vì checkpoint tốt nhất — phát hiện bằng cách đối chiếu metric lưu trong từng file, viết script kiểm chứng độc lập để sửa mà không cần train lại
- Hướng mở rộng: 3D-CNN (R3D), nhánh landmark bàn tay (MediaPipe)

**[NÓI]**
> "Kết quả cuối cùng — đã chốt hoàn toàn: Run 1 từ không-phẩy-sáu-sáu-bốn-tám sau fine-tune đạt không-phẩy-bảy-ba-mười-lăm; Run 2 từ không-phẩy-bảy-không-hai-mốt lên không-phẩy-bảy-một-sáu-hai. Bản ensemble có trọng số từ hai model fine-tune này là bản nhóm nộp chính thức — tất cả, nhắc lại, *không dùng một trọng số pretrained nào*.
>
> Trong quá trình làm, nhóm còn tự phát hiện và sửa một lỗi chọn nhầm checkpoint suy luận — chi tiết em xin trình bày nếu ban giám khảo quan tâm ở phần hỏi đáp. Tóm lại: nhóm bắt đầu từ dữ liệu, thiết kế bám đặc điểm dữ liệu và domain, tối ưu đúng Macro-F1, và kiểm chứng số liệu ở mọi bước. Nếu còn thời gian, nhóm sẽ bổ sung nhánh 3D-CNN và toạ độ bàn tay. Em xin cảm ơn và sẵn sàng nhận câu hỏi."

**[DỰ PHÒNG Q&A — nếu được hỏi về độ tin cậy số liệu / quy trình debug]**
> "Ở giữa chừng, nhóm phát hiện pipeline suy luận từng lỡ chọn nhầm checkpoint EMA chưa kịp hội tụ thay vì checkpoint tốt nhất thật sự — chỉ vì logic cũ ưu tiên EMA miễn là nó *tồn tại*, mà tồn tại không có nghĩa là tốt. Nhóm phát hiện bằng cách đối chiếu điểm số lưu trong từng file checkpoint, viết một script riêng để suy luận lại đúng checkpoint mà không cần train lại từ đầu. Đây là bài học nhóm rút ra: trong ML phải luôn kiểm chứng bằng con số, không tin tưởng mù quáng vào mặc định của code."

---

## Phụ lục — Mẹo trình bày (không chiếu)

- **Điểm ăn tiền** của bài là **Slide 2 (dedup/leakage)** và **Slide 5 (lý do chọn)** — đây là chỗ thể hiện tư duy, không phải chỗ liệt kê kỹ thuật. Dành nhịp nhấn mạnh ở hai slide này.
- Nếu **quá giờ**, cắt bớt ở Slide 6 (gộp còn 2 câu: "cân bằng lớp + EMA/AMP; ensemble trọng số theo F1").
- Nếu giám khảo hỏi sâu → chuyển sang file **`NOI_DUNG_CHI_TIET_CV.md`** (có sẵn câu trả lời cho các câu hỏi khó ở Mục 11).
- Luôn chủ động nói **"số liệu đang cập nhật"** khi tới Slide 7 để không bị bắt lỗi khi con số thay đổi.
- Câu chốt nên thuộc lòng: *"Chúng em bắt đầu từ dữ liệu, không từ model."*
