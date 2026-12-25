#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The scene of scene_games.h as a Unity game with UnityUpscalerBridge has it: drawn at half the picture's size with the camera's offset, and handed to
// "DLSS" for the rest, with the calls that the bridge makes (read in its ngx.cpp at 7b2adea; nothing of it is in here). The program that plays
// them has the bridge's name, by which the standalone knows it (front/UnityBridge.cpp). Included by standalone_test.cpp, 64-bit only.

inline constexpr char kBridgeShader[] = R"(
Texture2D now : register(t0);
cbuffer Own : register(b2) { float4 size; };
float4 FullVs(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1); }
float4 CopyPs(float4 at : SV_Position) : SV_Target0 { return now.Load(int3(at.xy, 0)); }
float4 TurnPs(float4 at : SV_Position) : SV_Target0 { return now.Load(int3(at.x, size.y - 1 - int(at.y), 0)); }
)";

class Bridge
{
public:
	~Bridge()
	{
		if (handle)
			release(handle);
	}
	static HMODULE Finds() { return LoadLibraryW(L"_nvngx.dll"); }
	bool Open(const char* api, void* device)
	{
		const HMODULE dll = Finds();
		NGXResult (*init)(unsigned long long, const wchar_t*, void*, unsigned, const void*) = nullptr;
		NGXResult (*allocate)(NGXParameter**) = nullptr;
		const auto get = [&](auto& f, const char* name) {
			f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dll ? GetProcAddress(dll, (std::string("NVSDK_NGX_") + api + "_" + name).c_str()) : nullptr);
			return f != nullptr;
		};
		return get(init, "Init_Ext") && get(allocate, "AllocateParameters") && get(create, "CreateFeature") && get(evaluate, "EvaluateFeature") && get(release, "ReleaseFeature") &&
			init(1u, L".", device, 0x14u, nullptr) == NGX_SUCCESS && allocate(&call) == NGX_SUCCESS;
	}
	bool Camera(void* context, UINT rw, UINT rh, UINT w, UINT h, int flags)
	{
		if (handle && release(std::exchange(handle, nullptr)) != NGX_SUCCESS)
			return false;
		call->Set("Width", rw);
		call->Set("Height", rh);
		call->Set("OutWidth", w);
		call->Set("OutHeight", h);
		call->Set("PerfQualityValue", 0);
		call->Set("DLSS.Feature.Create.Flags", flags);
		return create(context, 1u, call, &handle) == NGX_SUCCESS && handle;
	}
	// The textures of this picture are set
	bool Evaluate(void* context, UINT rw, UINT rh, std::pair<float, float> jitter, bool reversed, bool turned, unsigned state)
	{
		call->Set("Jitter.Offset.X", jitter.first);
		call->Set("Jitter.Offset.Y", jitter.second);
		call->Set("MV.Scale.X", static_cast<float>(rw) * vectors); // the vectors are shares of the picture
		call->Set("MV.Scale.Y", static_cast<float>(rh) * vectors);
		call->Set("Reset", calls == 0u || afresh ? 1 : 0);
		call->Set("Sharpness", 0.0f);
		call->Set("DLSS.Pre.Exposure", 1.0f);
		call->Set("FrameTimeDeltaInMsec", 33.0f);
		call->Set("DLSS.Input.Color.Subrect.Base.X", 0u);
		call->Set("DLSS.Input.Color.Subrect.Base.Y", 0u);
		call->Set("DLSS.Render.Subrect.Dimensions.Width", rw);
		call->Set("DLSS.Render.Subrect.Dimensions.Height", rh);
		call->Set("FSR.cameraNear", reversed ? 500.0f : 0.5f);
		call->Set("FSR.cameraFar", reversed ? 0.5f : 500.0f);
		call->Set("FSR.cameraFovAngleVertical", 0.9f);
		call->Set("Opti.Hudless.Flip", turned ? 1u : 0u);
		call->Set("Opti.Hudless.State", state);
		++calls;
		const bool ok = evaluate(context, handle, call, nullptr) == NGX_SUCCESS;
		refused += !ok;
		return ok;
	}
	NGXParameter* call = nullptr;
	uint32_t calls = 0u, refused = 0u;
	bool afresh = false; // the next call has no pictures before it
	float vectors = 1.0f; // -1: the wrong way round

private:
	NGXResult (*create)(void*, uint32_t, NGXParameter*, NGXHandle**) = nullptr;
	NGXResult (*evaluate)(void*, const NGXHandle*, const NGXParameter*, void*) = nullptr;
	NGXResult (*release)(NGXHandle*) = nullptr;
	NGXHandle* handle = nullptr;
};

class BridgeGame : public Game
{
public:
	Bridge bridge;
	uint32_t broken = 0u;                // calls behind which the game's own state wasn't what it was

	// Super resolution over sixteen pictures from a cut on, the camera moving by `step` pixels: decibels of the last eight, which is a whole round of the
	// camera's offsets, against the scene drawn at the picture's size. offsets, vectors: -1 tells the call the opposite
	struct Way
	{
		int step = kPan;
		float offsets = 1.0f, vectors = 1.0f;
	};
	struct Quality
	{
		double upscaled = 0.0, plain = 0.0; // what came out, and the small picture stretched
	};
	virtual bool Measures() const { return false; } // the others are here for what the generator gets
	virtual bool Begin(const Way&) { return false; }
	virtual bool End(Quality&) { return false; }
	virtual void Trace() {}

protected:
	UINT rw = 0u, rh = 0u;
	std::vector<SceneConstants> Draws(int x, std::pair<float, float> jitter, bool drawn, bool reversed) const
	{
		const float kx = static_cast<float>(width) / static_cast<float>(rw), ky = static_cast<float>(height) / static_cast<float>(rh);
		auto all = SceneDraws(width, height, pan, x, x - before);
		for (auto& c : all)
		{
			c.jitter[0] = jitter.first * kx;
			c.jitter[1] = jitter.second * ky;
			c.jitter[2] = drawn ? kx : 1.0f;
			c.jitter[3] = drawn ? ky : 1.0f;
			if (c.what == 0u)
				c.moveX = static_cast<float>(step);
			if (reversed)
				c.z = 1.0f - c.z;
		}
		return all;
	}
	int pan = 0, before = 0, step = kPan;
};

// The picture without the interface is upside down, as some of Unity's are with Direct3D 11
class BridgeGame11 final : public BridgeGame
{
public:
	bool Start(HWND window, UINT w, UINT h) override
	{
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
			return false;
		const auto adapter = Warp(factory.Get());
		const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
		if (FAILED(D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device, nullptr, &context)))
			return false;
		const auto make = [&](ComPtr<ID3D11PixelShader>& to, const ComPtr<ID3DBlob>& code) {
			return code && SUCCEEDED(device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &to));
		};
		const auto own = [](const char* entry, const char* profile) { return ShaderCode(kBridgeShader, sizeof(kBridgeShader) - 1u, entry, profile); };
		const auto vs = SceneCode("Vs", "vs_5_0"), full = own("FullVs", "vs_5_0");
		D3D11_BUFFER_DESC b{ sizeof(SceneConstants), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
		if (!vs || !full || FAILED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex)) ||
			FAILED(device->CreateVertexShader(full->GetBufferPointer(), full->GetBufferSize(), nullptr, &fullVertex)) || !make(pixel, SceneCode("Ps", "ps_5_0")) ||
			!make(panelPixel, SceneCode("PanelPs", "ps_5_0")) || !make(copyPixel, own("CopyPs", "ps_5_0")) || !make(turnPixel, own("TurnPs", "ps_5_0")) ||
			FAILED(device->CreateBuffer(&b, nullptr, &constants)))
			return false;
		const auto d = ChainDesc(w, h);
		return SUCCEEDED(factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain)) && bridge.Open("D3D11", device.Get()) && Targets(w, h);
	}
	bool Frame(int x) override
	{
		if (measures)
			x = before;
		pan += step;
		const auto jitter = SceneJitter(bridge.calls);
		const float none[4]{};
		ID3D11RenderTargetView* targets[2] = { scene.target.Get(), velocity.target.Get() };
		context->OMSetRenderTargets(2, targets, depth.Get());
		context->ClearRenderTargetView(velocity.target.Get(), none);
		context->ClearDepthStencilView(depth.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
		Scene(Draws(x, jitter, true, false), rw, rh);

		bridge.call->Set("Color", static_cast<ID3D11Resource*>(scene.texture.Get()));
		bridge.call->Set("Depth", static_cast<ID3D11Resource*>(depthTexture.Get()));
		bridge.call->Set("MotionVectors", static_cast<ID3D11Resource*>(velocity.texture.Get()));
		bridge.call->Set("Output", static_cast<ID3D11Resource*>(output.texture.Get()));
		bridge.call->Set("ExposureTexture", static_cast<ID3D11Resource*>(nullptr));
		bridge.call->Set("Opti.Hudless", static_cast<ID3D11Resource*>(without.texture.Get()));
		context->OMSetRenderTargets(1, picture.GetAddressOf(), nullptr);
		bridge.afresh = measures && (kept.empty());
		bridge.Evaluate(context.Get(), rw, rh, { jitter.first * way.offsets, jitter.second * way.offsets }, false, true, 0u);
		{
			ComPtr<ID3D11RenderTargetView> target;
			ComPtr<ID3D11VertexShader> vs;
			ComPtr<ID3D11PixelShader> ps;
			ComPtr<ID3D11ComputeShader> cs;
			ComPtr<ID3D11Buffer> cb;
			context->OMGetRenderTargets(1, &target, nullptr);
			context->VSGetShader(&vs, nullptr, nullptr);
			context->PSGetShader(&ps, nullptr, nullptr);
			context->CSGetShader(&cs, nullptr, nullptr);
			context->PSGetConstantBuffers(0, 1, &cb);
			broken += target != picture || vs != vertex || ps != pixel || cs || cb != constants;
		}
		before = x;
		if (measures)
			Keep(x, jitter);
		Copy(output, picture.Get(), copyPixel.Get());
		Copy(output, without.target.Get(), turnPixel.Get());
		context->OMSetRenderTargets(1, picture.GetAddressOf(), nullptr);
		context->PSSetShader(panelPixel.Get(), nullptr, 0);
		Scene({ ScenePanel(width, height) }, width, height, false);
		return SUCCEEDED(chain->Present(0, 0));
	}
	bool Resize(UINT w, UINT h) override
	{
		context->ClearState();
		picture.Reset();
		context->Flush();
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Targets(w, h);
	}
	bool Measures() const override { return true; }
	bool Begin(const Way& w) override
	{
		way = w;
		step = w.step;
		bridge.vectors = w.vectors;
		kept.clear();
		measures = true;
		return wanted.texture || Make(wanted, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
	}
	void Trace() override
	{
		const auto say = [](const char* what, int n, double ms = 0.0) { std::printf("TRACE %llu %s %d %.0f ms\n", GetTickCount64(), what, n, ms), std::fflush(stdout); };
		// whether the graphics card gets here, without waiting in the driver
		const auto through = [&](const char* what, int n) {
			ComPtr<ID3D11Query> q;
			const D3D11_QUERY_DESC d{ D3D11_QUERY_EVENT, 0 };
			device->CreateQuery(&d, &q);
			context->End(q.Get());
			context->Flush();
			const double began = Now();
			BOOL is = FALSE;
			while (context->GetData(q.Get(), &is, sizeof(is), 0) != S_OK && Now() - began < 8000.0)
				Sleep(5);
			say(is ? what : (std::string("STUCK ") + what).c_str(), n, Now() - began);
			return is != FALSE;
		};
		through("before", 0);
		for (int round = 0; round < 4; ++round)
			for (int n = 0; n < 6; ++n)
			{
				if (round >= 1)
				{
					ID3D11RenderTargetView* targets[2] = { scene.target.Get(), velocity.target.Get() };
					context->OMSetRenderTargets(2, targets, depth.Get());
					context->ClearDepthStencilView(depth.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
					Scene(Draws(before, SceneJitter(n), true, false), rw, rh);
					context->OMSetRenderTargets(0, nullptr, nullptr);
				}
				const bool ok = bridge.Evaluate(context.Get(), rw, rh, SceneJitter(n), false, true, 0u);
				say(ok ? "called" : "refused", round * 100 + n);
				if (round != 1 && !through("after the call", round * 100 + n))
				{
					Sleep(3000);
					through("later", round * 100 + n);
					Sleep(3000);
					return;
				}
				if (round == 3)
				{
					context->OMSetRenderTargets(1, wanted.target.GetAddressOf(), nullptr);
					Scene(Draws(before, {}, false, false), width, height);
					Keep(before, {});
					if (!through("after the copies", round * 100 + n))
						return;
					std::vector<uint8_t> got;
					say("reads", n);
					Pixels(kept.back().output.Get(), got);
					say("has read", n);
				}
			}
		kept.clear();
	}
	bool End(Quality& q) override
	{
		way = {};
		step = kPan;
		bridge.vectors = 1.0f;
		bridge.afresh = measures = false;
		double off = 0.0, offPlain = 0.0;
		size_t count = 0u;
		const double kx = static_cast<double>(width) / rw, ky = static_cast<double>(height) / rh;
		if (kept.size() < 16u)
			return false;
		for (size_t n = 8u; n < 16u; ++n)
		{
			std::vector<uint8_t> want, got, drawn;
			if (!Pixels(kept[n].wanted.Get(), want) || !Pixels(kept[n].output.Get(), got) || !Pixels(kept[n].scene.Get(), drawn))
				return false;
			for (UINT y = 12u; y < height * 7u / 10u - 12u; ++y)
				for (UINT x = 12u; x + 12u < width; ++x)
				{
					const double u = std::clamp((x + 0.5) / kx - 0.5 + kept[n].jitter.first, 0.0, rw - 1.001), v = std::clamp((y + 0.5) / ky - 0.5 + kept[n].jitter.second, 0.0, rh - 1.001);
					const auto x0 = static_cast<size_t>(u), y0 = static_cast<size_t>(v);
					const double fx = u - static_cast<double>(x0), fy = v - static_cast<double>(y0);
					const auto at = [&](size_t px, size_t py) { return static_cast<double>(drawn[(py * rw + px) * 4u]); };
					const double stretched = (at(x0, y0) * (1.0 - fx) + at(x0 + 1u, y0) * fx) * (1.0 - fy) + (at(x0, y0 + 1u) * (1.0 - fx) + at(x0 + 1u, y0 + 1u) * fx) * fy;
					const size_t i = (static_cast<size_t>(y) * width + x) * 4u;
					off += (want[i] - got[i]) * (want[i] - got[i]);
					offPlain += (want[i] - stretched) * (want[i] - stretched);
					++count;
				}
		}
		kept.clear();
		const auto decibels = [&](double wrong) { return 10.0 * std::log10(65025.0 * static_cast<double>(count) / (std::max)(wrong, 1e-3)); };
		q = { decibels(off), decibels(offPlain) };
		return true;
	}

private:
	struct Texture
	{
		ComPtr<ID3D11Texture2D> texture;
		ComPtr<ID3D11RenderTargetView> target;
		ComPtr<ID3D11ShaderResourceView> read;
	};
	bool Make(Texture& t, UINT w, UINT h, DXGI_FORMAT format, DXGI_FORMAT view, UINT more)
	{
		t = {};
		const D3D11_TEXTURE2D_DESC d{ w, h, 1, 1, format, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE | more, 0, 0 };
		D3D11_RENDER_TARGET_VIEW_DESC target{};
		target.Format = view;
		target.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
		D3D11_SHADER_RESOURCE_VIEW_DESC read{};
		read.Format = view;
		read.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
		read.Texture2D.MipLevels = 1;
		return SUCCEEDED(device->CreateTexture2D(&d, nullptr, &t.texture)) && SUCCEEDED(device->CreateRenderTargetView(t.texture.Get(), &target, &t.target)) &&
			SUCCEEDED(device->CreateShaderResourceView(t.texture.Get(), &read, &t.read));
	}
	// For later: to wait for the graphics card here would make a pause between the pictures
	void Keep(int x, std::pair<float, float> jitter)
	{
		context->OMSetRenderTargets(1, wanted.target.GetAddressOf(), nullptr);
		Scene(Draws(x, {}, false, false), width, height);
		const auto copy = [&](ID3D11Texture2D* from) {
			D3D11_TEXTURE2D_DESC d{};
			from->GetDesc(&d);
			d.Usage = D3D11_USAGE_STAGING;
			d.BindFlags = 0;
			d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
			ComPtr<ID3D11Texture2D> to;
			if (SUCCEEDED(device->CreateTexture2D(&d, nullptr, &to)))
				context->CopyResource(to.Get(), from);
			return to;
		};
		kept.push_back({ copy(wanted.texture.Get()), copy(output.texture.Get()), copy(scene.texture.Get()), jitter });
	}
	bool Pixels(ID3D11Texture2D* staging, std::vector<uint8_t>& out)
	{
		D3D11_TEXTURE2D_DESC d{};
		D3D11_MAPPED_SUBRESOURCE m{};
		if (!staging || FAILED(context->Map(staging, 0, D3D11_MAP_READ, 0, &m)))
			return false;
		staging->GetDesc(&d);
		out.resize(static_cast<size_t>(d.Width) * d.Height * 4u);
		for (UINT y = 0; y < d.Height; ++y)
			std::memcpy(out.data() + static_cast<size_t>(y) * d.Width * 4u, static_cast<const uint8_t*>(m.pData) + static_cast<size_t>(y) * m.RowPitch, static_cast<size_t>(d.Width) * 4u);
		context->Unmap(staging, 0);
		return true;
	}
	// Into the targets that are bound
	void Scene(const std::vector<SceneConstants>& draws, UINT w, UINT h, bool shader = true)
	{
		const D3D11_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
		context->RSSetViewports(1, &viewport);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
		context->VSSetShader(vertex.Get(), nullptr, 0);
		if (shader)
			context->PSSetShader(pixel.Get(), nullptr, 0);
		context->VSSetConstantBuffers(0, 1, constants.GetAddressOf());
		context->PSSetConstantBuffers(0, 1, constants.GetAddressOf());
		for (const auto& c : draws)
		{
			Constants(&c, sizeof(c));
			context->Draw(4, 0);
		}
	}
	void Constants(const void* c, size_t bytes)
	{
		D3D11_MAPPED_SUBRESOURCE m{};
		if (FAILED(context->Map(constants.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
			return;
		std::memcpy(m.pData, c, bytes);
		context->Unmap(constants.Get(), 0);
	}
	void Copy(const Texture& from, ID3D11RenderTargetView* to, ID3D11PixelShader* shader)
	{
		const float size[4] = { static_cast<float>(width), static_cast<float>(height) };
		const D3D11_VIEWPORT viewport{ 0.0f, 0.0f, size[0], size[1], 0.0f, 1.0f };
		ID3D11ShaderResourceView* const nothing = nullptr;
		Constants(size, sizeof(size));
		context->OMSetRenderTargets(1, &to, nullptr);
		context->RSSetViewports(1, &viewport);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		context->VSSetShader(fullVertex.Get(), nullptr, 0);
		context->PSSetShader(shader, nullptr, 0);
		context->PSSetConstantBuffers(2, 1, constants.GetAddressOf());
		context->PSSetShaderResources(0, 1, from.read.GetAddressOf());
		context->Draw(3, 0);
		context->PSSetShaderResources(0, 1, &nothing);
	}
	bool Targets(UINT w, UINT h)
	{
		width = w;
		height = h;
		rw = w / 2u;
		rh = h / 2u;
		wanted = {};
		ComPtr<ID3D11Texture2D> back;
		const D3D11_TEXTURE2D_DESC d{ rw, rh, 1, 1, DXGI_FORMAT_R32G8X24_TYPELESS, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE, 0, 0 };
		const D3D11_DEPTH_STENCIL_VIEW_DESC view{ DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D3D11_DSV_DIMENSION_TEXTURE2D };
		return SUCCEEDED(chain->GetBuffer(0, IID_PPV_ARGS(&back))) && SUCCEEDED(device->CreateRenderTargetView(back.Get(), nullptr, picture.ReleaseAndGetAddressOf())) &&
			SUCCEEDED(device->CreateTexture2D(&d, nullptr, depthTexture.ReleaseAndGetAddressOf())) &&
			SUCCEEDED(device->CreateDepthStencilView(depthTexture.Get(), &view, depth.ReleaseAndGetAddressOf())) &&
			Make(scene, rw, rh, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, 0) && Make(velocity, rw, rh, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, 0) &&
			Make(output, w, h, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_UNORDERED_ACCESS) &&
			Make(without, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, 0) && bridge.Camera(context.Get(), rw, rh, w, h, 2 | 64);
	}
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext> context;
	ComPtr<IDXGISwapChain1> chain;
	ComPtr<ID3D11RenderTargetView> picture;
	ComPtr<ID3D11Texture2D> depthTexture;
	ComPtr<ID3D11DepthStencilView> depth;
	Texture scene, velocity, output, without;
	ComPtr<ID3D11VertexShader> vertex, fullVertex;
	ComPtr<ID3D11PixelShader> pixel, panelPixel, copyPixel, turnPixel;
	ComPtr<ID3D11Buffer> constants;
	struct Kept
	{
		ComPtr<ID3D11Texture2D> wanted, output, scene; // for the processor
		std::pair<float, float> jitter;
	};
	std::vector<Kept> kept;
	Texture wanted;
	Way way;
	bool measures = false;
};

// In its depth near is 1, as in most of Unity's
class BridgeGame12 final : public BridgeGame, public DebugMessages
{
public:
	~BridgeGame12() override { Wait(done); }
	bool Start(HWND window, UINT w, UINT h) override
	{
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(D3D12CreateDevice(Warp(factory.Get()).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
			return false;
		device.As(&messages);
		D3D12_COMMAND_QUEUE_DESC q{};
		D3D12_DESCRIPTOR_HEAP_DESC targets{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 5, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 }, depths{ D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
		if (FAILED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) || FAILED(device->CreateDescriptorHeap(&targets, IID_PPV_ARGS(&heap))) ||
			FAILED(device->CreateDescriptorHeap(&depths, IID_PPV_ARGS(&depthHeap))) || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return false;
		for (auto& a : allocators)
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
				return false;
		if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0].Get(), nullptr, IID_PPV_ARGS(&list))))
			return false;
		list->Close();

		D3D12_ROOT_PARAMETER p{};
		p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		p.Constants = { 0, 0, sizeof(SceneConstants) / 4u };
		const D3D12_ROOT_SIGNATURE_DESC desc{ 1, &p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		const auto vs = SceneCode("Vs", "vs_5_0"), ps = SceneCode("Ps", "ps_5_0"), panel = SceneCode("PanelPs", "ps_5_0");
		if (!vs || !ps || !panel || FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))))
			return false;
		D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
		d.pRootSignature = root.Get();
		d.VS = { vs->GetBufferPointer(), vs->GetBufferSize() };
		d.PS = { ps->GetBufferPointer(), ps->GetBufferSize() };
		d.BlendState.RenderTarget[0].RenderTargetWriteMask = d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		d.SampleMask = UINT_MAX;
		d.RasterizerState = { D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE };
		d.RasterizerState.DepthClipEnable = TRUE;
		d.DepthStencilState.DepthEnable = TRUE;
		d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
		d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
		d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		d.NumRenderTargets = 2;
		d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.RTVFormats[1] = DXGI_FORMAT_R16G16_FLOAT;
		d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc.Count = 1;
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&scenePso))))
			return false;
		d.PS = { panel->GetBufferPointer(), panel->GetBufferSize() };
		d.DepthStencilState = {};
		d.NumRenderTargets = 1;
		d.RTVFormats[1] = DXGI_FORMAT_UNKNOWN;
		d.DSVFormat = DXGI_FORMAT_UNKNOWN;
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&panelPso))))
			return false;
		const auto chainDesc = ChainDesc(w, h);
		ComPtr<IDXGISwapChain1> c;
		return SUCCEEDED(factory->CreateSwapChainForHwnd(queue.Get(), window, &chainDesc, nullptr, nullptr, &c)) && SUCCEEDED(c.As(&chain)) && bridge.Open("D3D12", device.Get()) && Targets(w, h);
	}
	bool Frame(int x) override
	{
		pan += kPan;
		const auto jitter = SceneJitter(bridge.calls);
		const UINT i = chain->GetCurrentBackBufferIndex();
		if (!Wait(used[i]))
			return false;
		allocators[i]->Reset();
		list->Reset(allocators[i].Get(), scenePso.Get());
		constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		const auto barriers = [&](std::initializer_list<D3D12_RESOURCE_TRANSITION_BARRIER> all) {
			std::vector<D3D12_RESOURCE_BARRIER> b;
			for (const auto& t : all)
			{
				b.emplace_back();
				b.back().Transition = t;
			}
			list->ResourceBarrier(static_cast<UINT>(b.size()), b.data());
		};
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		const auto target = [&](UINT n) {
			auto h = heap->GetCPUDescriptorHandleForHeapStart();
			h.ptr += static_cast<SIZE_T>(n) * step;
			return h;
		};
		const auto draw = [&](const std::vector<SceneConstants>& draws, UINT w, UINT h) {
			const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
			const D3D12_RECT rect{ 0, 0, static_cast<LONG>(w), static_cast<LONG>(h) };
			list->RSSetViewports(1, &viewport);
			list->RSSetScissorRects(1, &rect);
			list->SetGraphicsRootSignature(root.Get());
			list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
			for (const auto& c : draws)
			{
				list->SetGraphicsRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
				list->DrawInstanced(4, 1, 0, 0);
			}
		};
		barriers({ { scene.Get(), 0, kRead, D3D12_RESOURCE_STATE_RENDER_TARGET }, { velocity.Get(), 0, kRead, D3D12_RESOURCE_STATE_RENDER_TARGET },
			{ depth.Get(), 0, kRead, D3D12_RESOURCE_STATE_DEPTH_WRITE } });
		const D3D12_CPU_DESCRIPTOR_HANDLE targets[2] = { target(3u), target(4u) };
		const auto z = depthHeap->GetCPUDescriptorHandleForHeapStart();
		const float none[4]{};
		list->ClearRenderTargetView(targets[1], none, 0, nullptr);
		list->ClearDepthStencilView(z, D3D12_CLEAR_FLAG_DEPTH, 0.0f, 0, 0, nullptr);
		list->OMSetRenderTargets(2, targets, FALSE, &z);
		draw(Draws(x, jitter, true, true), rw, rh);
		before = x;
		barriers({ { scene.Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET, kRead }, { velocity.Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET, kRead },
			{ depth.Get(), 0, D3D12_RESOURCE_STATE_DEPTH_WRITE, kRead }, { output.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS } });

		bridge.call->Set("Color", scene.Get());
		bridge.call->Set("Depth", depth.Get());
		bridge.call->Set("MotionVectors", velocity.Get());
		bridge.call->Set("Output", output.Get());
		bridge.call->Set("ExposureTexture", static_cast<ID3D12Resource*>(nullptr));
		bridge.call->Set("Opti.Hudless", without.Get());
		bridge.Evaluate(list.Get(), rw, rh, jitter, true, false, D3D12_RESOURCE_STATE_COPY_SOURCE);

		barriers({ { output.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE }, { without.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST },
			{ buffers[i].Get(), 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST } });
		list->CopyResource(buffers[i].Get(), output.Get());
		list->CopyResource(without.Get(), output.Get());
		barriers({ { without.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE }, { buffers[i].Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET } });
		const auto back = target(i);
		list->OMSetRenderTargets(1, &back, FALSE, nullptr);
		list->SetPipelineState(panelPso.Get());
		draw({ ScenePanel(width, height) }, width, height);
		barriers({ { buffers[i].Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT } });
		list->Close();
		ID3D12CommandList* lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);
		const HRESULT hr = chain->Present(0, 0);
		queue->Signal(fence.Get(), ++done);
		used[i] = done;
		return SUCCEEDED(hr);
	}
	bool Resize(UINT w, UINT h) override
	{
		if (!Wait(done))
			return false;
		for (auto& b : buffers)
			b.Reset();
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Targets(w, h);
	}

private:
	bool Targets(UINT w, UINT h)
	{
		width = w;
		height = h;
		rw = w / 2u;
		rh = h / 2u;
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		for (UINT i = 0; i < 3u; ++i, at.ptr += step)
		{
			if (FAILED(chain->GetBuffer(i, IID_PPV_ARGS(&buffers[i]))))
				return false;
			device->CreateRenderTargetView(buffers[i].Get(), nullptr, at);
		}
		const auto make = [&](ComPtr<ID3D12Resource>& r, UINT rwOrW, UINT rhOrH, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
			const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
			const D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, rwOrW, rhOrH, 1, 1, format, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, flags };
			D3D12_CLEAR_VALUE clear{}; // 0 is far in the depth, too
			clear.Format = format == DXGI_FORMAT_R32_TYPELESS ? DXGI_FORMAT_D32_FLOAT : format;
			const bool drawn = (flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
			return SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, drawn ? &clear : nullptr, IID_PPV_ARGS(r.ReleaseAndGetAddressOf())));
		};
		constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		if (!make(scene, rw, rh, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRead) ||
			!make(velocity, rw, rh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRead) ||
			!make(depth, rw, rh, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, kRead) ||
			!make(output, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE) ||
			!make(without, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_SOURCE))
			return false;
		device->CreateRenderTargetView(scene.Get(), nullptr, at);
		at.ptr += step;
		device->CreateRenderTargetView(velocity.Get(), nullptr, at);
		D3D12_DEPTH_STENCIL_VIEW_DESC view{};
		view.Format = DXGI_FORMAT_D32_FLOAT;
		view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
		device->CreateDepthStencilView(depth.Get(), &view, depthHeap->GetCPUDescriptorHandleForHeapStart());
		return bridge.Camera(list.Get(), rw, rh, w, h, 2 | 8 | 64);
	}
	bool Wait(UINT64 value)
	{
		if (!fence || fence->GetCompletedValue() >= value)
			return true;
		const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		fence->SetEventOnCompletion(value, e);
		const bool ok = WaitForSingleObject(e, 5000) == WAIT_OBJECT_0;
		CloseHandle(e);
		return ok;
	}
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12DescriptorHeap> heap, depthHeap;
	ComPtr<ID3D12CommandAllocator> allocators[3];
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> scenePso, panelPso;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12Resource> buffers[3], scene, velocity, depth, output, without;
	ComPtr<IDXGISwapChain3> chain;
	UINT64 done = 0u, used[3]{};
};

// What the generator gets: the game's motion and depth, and the picture that it shows without the panel
template <class Find, class Play>
void BridgeChecks(BridgeGame& game, const std::wstring& motion, const Find& find, const Play& play)
{
	const bool found = find();
	Check("the depth and the motion vectors of the bridge's calls are taken", found, std::to_string(game.bridge.calls) + " calls");
	if (!found || !play(24))
		return;
	int wall = 0, wallRight = 0, under = 0, underRight = 0, flat = 0, flatRight = 0, beside = 0, same = 0, covered = 0, differ = 0;
	std::string wrong;
	const auto look = [&] {
		wall = wallRight = under = underRight = flat = flatRight = beside = same = covered = differ = 0;
		wrong.clear();
		std::istringstream in(Text(motion));
		std::string line;
		while (std::getline(in, line))
		{
			float x = 0.0f, y = 0.0f, mx = 0.0f, my = 0.0f, depth = 0.0f;
			int c[6]{};
			const int read = sscanf_s(line.c_str(), "%f,%f,%f,%f,%f,%d,%d,%d,%d,%d,%d", &x, &y, &mx, &my, &depth, &c[0], &c[1], &c[2], &c[3], &c[4], &c[5]);
			if (read < 5)
				continue;
			const auto within = [&](float by) { return x > kPanel[0] - by && x < kPanel[2] + by && y > kPanel[1] - by && y < kPanel[3] + by; };
			const int most = (std::max)({ std::abs(c[0] - c[3]), std::abs(c[1] - c[4]), std::abs(c[2] - c[5]) });
			const bool isWall = std::fabs(depth - (1.0f - kWallDepth)) < 0.02f, moves = std::fabs(mx + static_cast<float>(kPan)) < 0.3f && std::fabs(my) < 0.3f;
			const bool panel = within(-8.0f), edge = !panel && within(8.0f);
			if (read == 11 && panel)
				++covered, differ += most > 8;
			else if (read == 11 && !edge)
				++beside, same += most <= 1;
			const bool isBar = std::fabs(depth - (1.0f - kBarDepth)) < 0.02f;
			if (isBar || edge)
				continue;
			if (panel) // behind it the scene moves on
				++under, underRight += isWall && moves;
			else
			{
				++wall;
				wallRight += isWall && moves;
				if (!(isWall && moves) && wrong.size() < 200u)
					wrong += " " + line;
			}
			if (read == 11 && y > static_cast<float>(game.height) * 0.7f + 8.0f)
				++flat, flatRight += std::abs(c[0] - 16) < 10 && std::abs(c[1] - 32) < 10 && std::abs(c[2] - 64) < 10;
		}
	};
	look();
	// Behind the panel are four places. The scene's color is nearly the panel's at one in nine, by chance, which made this fail with every seventeenth
	// picture. So where the two differ at some and not at enough, another picture is looked at. With the panel in it they would differ at none
	for (int again = 0; again < 2 && differ > 0 && differ * 4 < covered * 3 && play(8); ++again)
		look();
	const auto share = [](int right, int all) { return std::to_string(right) + " of " + std::to_string(all); };
	Check("the wall has the motion and the depth of the calls", wall >= 60 && wallRight * 20 >= wall * 19, share(wallRight, wall) + wrong);
	Check("the generator has the picture without the interface", covered >= 4 && differ * 4 >= covered * 3 && underRight * 4 >= under * 3, share(differ, covered) + " places of the panel, motion " +
		share(underRight, under));
	Check("it is the same picture the same way up", beside >= 60 && same == beside, share(same, beside));
	Check("what the game shows is what came out of the call", flat >= 20 && flatRight * 20 >= flat * 19, share(flatRight, flat));
	Check("every call was answered, and the game's state is its own", game.bridge.refused == 0u && game.broken == 0u, std::to_string(game.bridge.refused) + " refused, " + std::to_string(game.broken) +
		" broken of " + std::to_string(game.bridge.calls));
	const auto quality = [&](const BridgeGame::Way& way, BridgeGame::Quality& q) { return game.Begin(way) && play(16) && game.End(q); };
	BridgeGame::Quality still, stillWrong, moving, movingWrong;
	if (game.Measures())
	{
		const bool all = quality({ 0 }, still) && quality({ 0, -1.0f }, stillWrong) && quality({ 5 }, moving) && quality({ 5, 1.0f, -1.0f }, movingWrong);
		const auto said = [](const BridgeGame::Quality& q, const char* other, double decibels) {
			char text[128];
			std::snprintf(text, sizeof(text), "%.1f dB, the small picture stretched %.1f dB, %s %.1f dB", q.upscaled, q.plain, other, decibels);
			return std::string(text);
		};
		Check("super resolution of a still scene finds its fine lines", all && still.upscaled > still.plain + 4.0 && still.upscaled > stillWrong.upscaled + 8.0,
			said(still, "with the offsets the wrong way round", stillWrong.upscaled));
		Check("and with the camera moving it keeps them", all && moving.upscaled > moving.plain + 1.0 && moving.upscaled > movingWrong.upscaled + 8.0,
			said(moving, "with the vectors the wrong way round", movingWrong.upscaled));
	}
	game.Trace();
}
