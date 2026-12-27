XeMFG: đo trên card thật
========================

1. Giải nén cả thư mục này ra chỗ nào cũng được.
2. Chép libxess_fg.dll từ thư mục game (hoặc của OptiScaler) vào đây. Tệp này của Intel nên không nằm trong gói.
3. Tắt game và các chương trình dùng card, rồi bấm đúp Measure.bat. Mất khoảng 3 phút.
4. Gửi lại tệp XeMFG-Measure.txt.

Chương trình tạo khung trên card của máy bằng từng đường chạy của mod, đo thời gian GPU của một khung tạo, rồi so ảnh với ảnh thật.
Nó chỉ ghi vào thư mục này.

Đường nào ghi "not run" là card không chạy được đường đó. "failed" là có lỗi, xin gửi kèm các dòng bên dưới nó.

Tùy chọn: Measure.bat -Size 3840x2160 -Seconds 12 -Frames 3
