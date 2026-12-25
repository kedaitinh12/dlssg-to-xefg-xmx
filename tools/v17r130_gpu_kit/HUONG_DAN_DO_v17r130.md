# Hướng Dẫn Đo Windows/GPU — XeFG v17r130 Preview Sync (Bản Build GitHub Actions)

Bộ file này đã được biên dịch sẵn trên **GitHub Actions (Windows x64 Release)** — **không cần cài Visual Studio hay MSBuild** trên máy test.

## 1. Tải 2 artifact từ GitHub Actions (nhánh `test/v17r130-preview-sync`)
1. `dlssg-to-xefg-<run>`: bản cài đặt đầy đủ vào game (`custom\XeMFG XMX\dlssg\...` + `plugins\...` + WMMA/Vulkan shaders).
2. `v17r130-gpu-test-kit-<run>`: chứa sẵn `probe.exe`, `dlssg_to_xefg_intel_is_better.dll`, `run_probe.cmd`, `capture_presentmon.cmd`, `analyze_v17r130_run.py` và hướng dẫn này.

---

## 2. Bước 1 — Chạy Pre-Init Capability Probe (1 lệnh)

Giải nén `v17r130-gpu-test-kit-<run>` ra ví dụ `C:\Temp\v17r130-kit`, mở Command Prompt và chạy với file `libxess_fg.dll` Intel thật (đúng bản game đang dùng):

```cmd
C:\Temp\v17r130-kit\run_probe.cmd "D:\DuongDanToi\libxess_fg.dll"
```

**Điều kiện PASS:**
- `probe.out` in đủ 3 dòng `call=1..3 NGX=0x00000001 current=1 legacy=1` và `Standalone pre-Init capability PASS`.
- Không có `Unexpected live XeFG module after query`.
- Kết quả tự động lưu tại `C:\Temp\v17r130-kit\probe.out` và `probe.err`.

---

## 3. Bước 2 — Chuẩn bị môi trường đo GPU sạch

1. Cài bản mod từ artifact `dlssg-to-xefg-<run>` vào thư mục game (hoặc giữ song song thư mục `#580` để chạy A/B).
2. Dùng GPU hỗ trợ **WMMA** và đường **NvngxFG** gọi `PopulateParameters`.
3. Trong `OptiScaler.ini`:
   - Đặt `LogLevel=2` (Info) — tránh `LogLevel=0` làm log phình gần 100 MB gây nhiễu frametime/PCL.
   - Bật **FlipMetering / Target FPS** và kiểm tra ở đầu `OptiScaler.log` rằng **không có** dòng `NvApiHooks::hkNvAPI_QueryInterface FlipMetering is disabled!`.
   - Tắt HUD post-composite và split compare; khóa cùng cảnh, độ phân giải và hệ số Multiplier.
4. Cài **Intel PresentMon v2.x** (chạy Command Prompt bằng quyền **Administrator** để lấy được cột `msClickToPhotonLatency` / `AllInputToPhotonLatency`).

---

## 4. Bước 3 — Chạy ma trận đo A/B (4 tổ hợp × 3 lượt, 60 giây/lượt)

| Tổ hợp | Build | FlipMeter Target FPS | Lệnh gợi ý |
|---|---|---|---|
| `580_flip_off` | Baseline `#580` | OFF | `capture_presentmon.cmd Game.exe 580_flip_off_r1 60` |
| `580_flip_on` | Baseline `#580` | ON | `capture_presentmon.cmd Game.exe 580_flip_on_r1 60` |
| `130_flip_off` | `v17r130 Preview Sync` | OFF | `capture_presentmon.cmd Game.exe 130_flip_off_r1 60` |
| `130_flip_on` | `v17r130 Preview Sync` | ON | `capture_presentmon.cmd Game.exe 130_flip_on_r1 60` |

Sau mỗi lượt, copy `OptiScaler.log` và `dlssg_to_xefg_intel_is_better.log` vào đúng thư mục `captures\<NhanLuotDo>\`.

*(Kiểm tra thêm XeFG Host auto-attach: chạy 3 cold start `FGOutput=XeFG` cho mỗi build `#580` và `v17r130`, đối chiếu thứ tự `xefg_host attach` → `D3D12CreateContext` → `xefg_host_init` → `xefg_host_execute`.)*

---

## 5. Bước 4 — Tự động kiểm chứng & xuất bảng tổng hợp

```cmd
python C:\Temp\v17r130-kit\analyze_v17r130_run.py --compare C:\Temp\v17r130-kit\captures
```

**Tiêu chí đạt:**
- `FlipDisabled = 0`, khóa `InterpolationTime` không còn `FAIL` hàng loạt.
- `wmma_route` hoạt động và có `custom_interp_time` với `t` trong `(0, 1)`.
- `eval_fail = 0`, `incomplete = 0`, `late = 0`.
- Bảng `comparison_summary.csv` có đủ **Avg FPS, 1% Low, PCL Avg/P95, GPU ms**.

**File gửi lại để chốt nghiệm thu:** `probe.out`, `probe.err`, `captures\comparison_summary.csv`, và `OptiScaler.log` + `dlssg_to_xefg_intel_is_better.log` của lượt `130_flip_on` & `580_flip_on`.
