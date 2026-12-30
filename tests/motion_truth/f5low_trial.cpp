// Trial, not to be merged: the optical flow with other forms of Match against the one that is embedded: the same vectors, nearness to the truth, time on WARP
#define main movers_main
#include "movers.cpp"
#undef main
#include "../../third_party/optical_f5low/F5LowShaderBytecode.h"
#include <fstream>
#include <sstream>
extern F5LowShaderBytecode::Shader gTrialMatch;
static std::vector<char> File(const char* n) { std::ifstream f(n, std::ios::binary); std::stringstream s; s << f.rdbuf(); const std::string t = s.str(); return { t.begin(), t.end() }; }
int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0); SetUnhandledExceptionFilter(Crashed);
	const bool useDepth = argc > 1 && std::string(argv[1]) == "depth";
	truth::Scene scene; scene.Make(); Gpu g; g.Start();
	const std::vector<char> text = File("f5.hlsl");
	struct Form { const char* name; std::vector<char> code; OpticalFlowDx12 flow; double ms = 0; Tallies t; uint64_t other = 0, all = 0; double most = 0; std::vector<uint16_t> now; };
	static Form forms[4]; forms[0].name = "embedded"; forms[1].name = "compiled anew"; forms[2].name = "tile"; forms[3].name = "tile, 16 bits";
	for (int i = 1; i <= 2; ++i)
	{
		D3D_SHADER_MACRO m[] = { { i == 2 ? "F5_TILE" : "F5_NONE", "1" }, {} }; ComPtr<ID3DBlob> code, says;
		if (FAILED(D3DCompile(text.data(), text.size(), "f5", m, nullptr, "Match", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &says))) { std::printf("%s\n", says ? (const char*)says->GetBufferPointer() : "?"); return 1; }
		forms[i].code.assign((const char*)code->GetBufferPointer(), (const char*)code->GetBufferPointer() + code->GetBufferSize());
	}
	std::printf("anew is %s the embedded one (%zu, %zu bytes)\n", forms[1].code.size() == sizeof(F5LowShaderBytecode::OpticalFlow_Match) && !std::memcmp(forms[1].code.data(), F5LowShaderBytecode::OpticalFlow_Match, forms[1].code.size()) ? "byte for byte" : "NOT", forms[1].code.size(), sizeof(F5LowShaderBytecode::OpticalFlow_Match));
	std::printf("tile: %zu bytes\n", forms[2].code.size());
	forms[3].code = File("half.dxil");
	const int kForms = 2; { std::ofstream o("match.cso", std::ios::binary); o.write(forms[1].code.data(), forms[1].code.size()); }
	for (int i = 0; i < kForms; ++i)
	{
		gTrialMatch = {}; if (i) { gTrialMatch.code = reinterpret_cast<const unsigned char*>(forms[i].code.data()); gTrialMatch.size = forms[i].code.size(); }
		if (!forms[i].flow.Init(g.device.Get())) { std::printf("%s: %s\n", forms[i].name, forms[i].flow.Error().c_str()); return 1; }
	}
	const UINT pitch = (kWidth * 4 + 255) & ~255u, back = (W * 8 + 255) & ~255u;
	const auto picture = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R8G8B8A8_UNORM, kWidth, kHeight, kRead), depth = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R32_FLOAT, kWidth, kHeight, kRead);
	const auto up = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * kHeight * 2, 1, D3D12_RESOURCE_STATE_GENERIC_READ), up2 = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * kHeight, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
	const auto down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, back * H, 1, D3D12_RESOURCE_STATE_COPY_DEST);
	uint8_t *a = nullptr, *b = nullptr; OK(up->Map(0, nullptr, reinterpret_cast<void**>(&a))); OK(up2->Map(0, nullptr, reinterpret_cast<void**>(&b)));
	LARGE_INTEGER second; QueryPerformanceFrequency(&second);
	for (uint32_t frame = 1; frame <= 88; ++frame)
	{
		const truth::Frame& now = scene.At(frame);
		for (uint32_t y = 0; y < kHeight; ++y) { for (uint32_t x = 0; x < kWidth; ++x) std::memset(a + size_t(y) * pitch + x * 4, now.grey[size_t(y) * kWidth + x], 4); std::memcpy(b + size_t(y) * pitch, &now.depth[size_t(y) * kWidth], kWidth * 4); }
		g.Move(picture.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST); g.Move(depth.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST);
		auto to = Tex(picture.Get()); auto from = Buf(up.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, kWidth, kHeight, pitch); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		to = Tex(depth.Get()); from = Buf(up2.Get(), DXGI_FORMAT_R32_FLOAT, kWidth, kHeight, pitch); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		g.Move(picture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead); g.Move(depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead); g.Run();
		for (int n = 0; n < kForms; ++n)
		{
			Form& f = forms[frame & 1 ? n : kForms - 1 - n];
			if (!f.flow.Dispatch(g.list.Get(), picture.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, useDepth ? depth.Get() : nullptr, useDepth ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN, true)) { std::printf("dispatch: %s\n", f.flow.Error().c_str()); return 1; }
			LARGE_INTEGER t0, t1; QueryPerformanceCounter(&t0); g.Run(); QueryPerformanceCounter(&t1);
			if (frame > 8) f.ms += (t1.QuadPart - t0.QuadPart) * 1000.0 / second.QuadPart / 80.0;
			if (!f.flow.FlowValid()) continue;
			const auto kShown = kRead | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
			g.Move(f.flow.Flow(), kShown, D3D12_RESOURCE_STATE_COPY_SOURCE);
			to = Buf(down.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, back); from = Tex(f.flow.Flow()); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			g.Move(f.flow.Flow(), D3D12_RESOURCE_STATE_COPY_SOURCE, kShown); g.Run();
			const uint8_t* m = nullptr; OK(down->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&m)))); f.now.resize(size_t(W) * H * 4);
			for (uint32_t y = 0; y < H; ++y) std::memcpy(&f.now[size_t(y) * W * 4], m + size_t(y) * back, W * 8); down->Unmap(0, nullptr);
			if (frame > 24) for (uint32_t y = 0; y < kHeight; y += 2) for (uint32_t x = 0; x < kWidth; x += 2)
			{
				const size_t at = size_t(y) * kWidth + x; if (now.region[at] >= truth::kRegions) continue;
				const uint16_t* v = &f.now[(size_t(y / 2) * W + x / 2) * 4]; const double tx = now.MotionX(at), ty = now.MotionY(at);
				f.t[now.region[at]].Add(std::hypot(Half(v[0]) - tx, Half(v[1]) - ty), std::hypot(tx, ty));
			}
		}
		for (int i = 1; i < kForms; ++i) for (size_t k = 0; k < forms[i].now.size(); k += 4)
		{
			++forms[i].all; const uint16_t *x = &forms[0].now[k], *y = &forms[i].now[k];
			if (std::memcmp(x, y, 8)) { ++forms[i].other; forms[i].most = (std::max)(forms[i].most, double(std::hypot(Half(x[0]) - Half(y[0]), Half(x[1]) - Half(y[1])))); }
		}
	}
	for (int i = 0; i < kForms; ++i) { Show(forms[i].name, forms[i].t); std::printf("FORM %s, %-14s %.2f ms a picture on WARP, %.4f %% of the vectors differ, by %.3f at most\n", useDepth ? "depth" : "no depth", forms[i].name, forms[i].ms, forms[i].all ? forms[i].other * 100.0 / forms[i].all : 0.0, forms[i].most); }
	return 0;
}
