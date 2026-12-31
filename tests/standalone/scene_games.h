#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Two games that draw their picture like a real one, for the search for a game's own depth and motion vectors (SceneData=1): a wall with a
// pattern that pans, a bar in front of it, both with depth and written into a velocity target, and a panel that stands still over them, which
// is only in the picture. Included by standalone_test.cpp.

struct SceneConstants
{
	float width, height, pan, marked; // marked: the bar has a pattern of its own, above the place where Look sees it
	float moveX, moveY;
	uint32_t what; // 0 the wall, 1 the bar, 2 the panel
	float z;
	float box[4];
	float jitter[4]; // how far the picture is moved, in pixels: the first two. And how many of them one that is drawn has across and down, 0: one
};
static_assert(sizeof(SceneConstants) == 64u);

constexpr int kPan = 5; // pixels to the right with every picture
constexpr float kWallDepth = 0.9f, kBarDepth = 0.3f; // 0 is near
constexpr float kPanel[4] = { 24.0f, 24.0f, 160.0f, 136.0f };

inline constexpr char kSceneShader[] = R"(
cbuffer C : register(b0) { float2 size; float pan; float marked; float2 move; uint what; float z; float4 box; float4 jitter; };
float4 Vs(uint id : SV_VertexID) : SV_Position
{
	const float2 p = lerp(box.xy, box.zw, float2(id & 1, id >> 1)) + jitter.xy;
	return float4(p.x / size.x * 2 - 1, 1 - p.y / size.y * 2, z, 1);
}
static const uint kCorners[6] = { 0, 1, 2, 2, 1, 3 };
float4 ListVs(uint id : SV_VertexID) : SV_Position { return Vs(kCorners[id]); } // two triangles, as an interface has them
float Hash(uint2 p) { uint h = p.x * 374761393u + p.y * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return float((h ^ (h >> 16)) & 255u) / 255.0; }
float3 Color(float2 at)
{
	const float3 dark = float3(16, 32, 64) / 255.0, light = float3(240, 224, 192) / 255.0;
	if (what == 1 && (marked == 0.0 || at.y > size.y * 0.7))
		return light;
	if (what == 0 && at.y > size.y * 0.7)
		return dark;
	const float2 w = (what == 2 ? at : what == 1 ? at - box.xy : float2(at.x - pan + 16384.0, at.y)) / (what == 2 ? 3.0 : 6.0);
	const uint2 c = uint2(w);
	const float2 f = smoothstep(0.0, 1.0, frac(w));
	return lerp(dark, light, lerp(lerp(Hash(c), Hash(c + uint2(1, 0)), f.x), lerp(Hash(c + uint2(0, 1)), Hash(c + uint2(1, 1)), f.x), f.y));
}
void Ps(float4 at : SV_Position, out float4 color : SV_Target0, out float2 velocity : SV_Target1)
{
	color = float4(Color(at.xy * (jitter.z > 0 ? jitter.zw : 1) - jitter.xy), 1.0);
	velocity = -move / size; // where it was, in shares of the picture
}
// The same, and beside it which way the wall and the bar face in the game's world, with some relief, and what they're made of: as Unreal draws them
void SurfacePs(float4 at : SV_Position, out float4 color : SV_Target0, out float4 normal : SV_Target1, out float4 material : SV_Target2, out float2 velocity : SV_Target3)
{
	Ps(at, color, velocity);
	normal = float4(normalize(float3(0.6, 0, 0.8) + float3(0.8, 0, -0.6) * (frac(at.x / 24.0) < 0.5 ? 0.3 : -0.3)) * 0.5 + 0.5, 0);
	material = float4(0, 0.5, 0.7, 1);
}
float4 PanelPs(float4 at : SV_Position) : SV_Target0 { return float4(Color(at.xy), 1.0); }
)";

inline ComPtr<ID3DBlob> ShaderCode(const char* source, size_t bytes, const char* entry, const char* profile)
{
	using Compile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
	static const auto compile = reinterpret_cast<Compile>(GetProcAddress(LoadLibraryW(L"d3dcompiler_47.dll"), "D3DCompile"));
	ComPtr<ID3DBlob> code, errors;
	if (!compile || FAILED(compile(source, bytes, nullptr, nullptr, nullptr, entry, profile, 0, 0, &code, &errors)))
		std::printf("the game's shader: %s\n", errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no compiler");
	return code;
}
inline ComPtr<ID3DBlob> SceneCode(const char* entry, const char* profile) { return ShaderCode(kSceneShader, sizeof(kSceneShader) - 1u, entry, profile); }

// What there is to draw: the wall in 20 pieces, as a game has many draws, and the bar
inline std::vector<SceneConstants> SceneDraws(UINT w, UINT h, int pan, int x, int moved)
{
	std::vector<SceneConstants> all;
	const float fw = static_cast<float>(w), fh = static_cast<float>(h);
	for (int i = 0; i < 20; ++i)
		all.push_back({ fw, fh, static_cast<float>(pan), 0.0f, static_cast<float>(kPan), 0.0f, 0u, kWallDepth,
			{ fw * static_cast<float>(i % 5) / 5.0f, fh * static_cast<float>(i / 5) / 4.0f, fw * static_cast<float>(i % 5 + 1) / 5.0f, fh * static_cast<float>(i / 5 + 1) / 4.0f } });
	all.push_back({ fw, fh, static_cast<float>(pan), 0.0f, static_cast<float>(moved), 0.0f, 1u, kBarDepth, { static_cast<float>(x), 0.0f, static_cast<float>(x + kBar), fh } });
	return all;
}
// Temporal anti-aliasing as some games have it: it writes what it keeps for the next picture beside the one that is shown, and its camera's offset
// is somewhere in its constants, +y up. Where it ran, the picture it shows has a violet square in the corner
inline constexpr char kTaaShader[] = R"(
Texture2D now : register(t0); Texture2D before : register(t1); Texture2D<float2> vectors : register(t2); Texture2D<float> depth : register(t3);
cbuffer Own : register(b2) { float4 size; float4 offset; };
float4 FullVs(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1); }
void TaaPs(float4 at : SV_Position, out float4 keep : SV_Target0, out float4 shown : SV_Target1)
{
	const int2 p = int2(at.xy);
	const int2 was = p + int2(round(vectors.Load(int3(p, 0)) * size.xy));
	const bool inside = all(was >= 0) && all(was < int2(size.xy)) && depth.Load(int3(p, 0)) < 1.0;
	keep = lerp(now.Load(int3(p, 0)), before.Load(int3(was, 0)), inside ? 0.875 + 0.0 * offset.x : 0.0);
	shown = all(p >= int2(size.xy) - 8) ? float4(1, 0, 1, 1) : keep;
}
float4 CopyPs(float4 at : SV_Position) : SV_Target0 { return now.Load(int3(at.xy, 0)); }
)";
inline ComPtr<ID3DBlob> TaaCode(const char* entry, const char* profile) { return ShaderCode(kTaaShader, sizeof(kTaaShader) - 1u, entry, profile); }

// An interface in a texture of its own, and the pass that lays it over the scene
inline constexpr char kApartShader[] = R"(
Texture2D scene : register(t0); Texture2D layer : register(t1);
float4 FullVs(uint id : SV_VertexID) : SV_Position { return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1); }
float4 LayPs(float4 at : SV_Position) : SV_Target0 { const float4 over = layer.Load(int3(at.xy, 0)); return float4(scene.Load(int3(at.xy, 0)).rgb * (1.0 - over.a) + over.rgb, 1.0); }
)";

struct TaaConstants
{
	float size[4], offset[4];
};

// How the camera is moved for the picture with this number, in its pixels: Halton's points 2 and 3, eight of them
inline std::pair<float, float> SceneJitter(uint32_t number)
{
	const auto halton = [](uint32_t i, uint32_t base) {
		float f = 1.0f, r = 0.0f;
		for (; i != 0u; i /= base)
			r += (f /= static_cast<float>(base)) * static_cast<float>(i % base);
		return r - 0.5f;
	};
	return { halton(number % 8u + 1u, 2u), halton(number % 8u + 1u, 3u) };
}

inline SceneConstants ScenePanel(UINT w, UINT h)
{
	return { static_cast<float>(w), static_cast<float>(h), 0.0f, 0.0f, 0.0f, 0.0f, 2u, 0.0f, { kPanel[0], kPanel[1], kPanel[2], kPanel[3] } };
}

class SceneGame11 final : public Game
{
public:
	// taa: it has temporal anti-aliasing of its own
	explicit SceneGame11(bool taa = false) : smooths(taa) {}
	std::vector<std::pair<float, float>> replaced; // the camera's offsets of the pictures whose anti-aliasing something else did
	size_t pictures = 0;
	uint32_t taaShader = 0; // the CRC-32 of its anti-aliasing's bytecode
	bool apart = false;     // the panel is drawn into a texture of its own from now on, and laid over the scene by the last pass
	bool surfaces = false;  // from now on it draws which way everything faces, too
	bool Start(HWND window, UINT w, UINT h) override
	{
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
			return false;
		const auto adapter = Warp(factory.Get());
		const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
		if (FAILED(D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device, nullptr, &context)))
			return false;
		const auto vs = SceneCode("Vs", "vs_5_0"), ps = SceneCode("Ps", "ps_5_0"), panel = SceneCode("PanelPs", "ps_5_0");
		D3D11_BUFFER_DESC b{ sizeof(SceneConstants), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
		if (!vs || !ps || !panel || FAILED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex)) ||
			FAILED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &pixel)) ||
			FAILED(device->CreatePixelShader(panel->GetBufferPointer(), panel->GetBufferSize(), nullptr, &panelPixel)) || FAILED(device->CreateBuffer(&b, nullptr, &constants)))
			return false;
		const auto d = ChainDesc(w, h);
		if (FAILED(factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain)) || !Targets(w, h))
			return false;
		if (!smooths)
			return true;
		// Made after the swap chain, as most games make their shaders
		const auto full = TaaCode("FullVs", "vs_5_0"), taa = TaaCode("TaaPs", "ps_5_0"), copy = TaaCode("CopyPs", "ps_5_0");
		b.ByteWidth = sizeof(TaaConstants);
		if (!full || !taa || !copy)
			return false;
		taaShader = known_taa::Crc32(taa->GetBufferPointer(), taa->GetBufferSize());
		return SUCCEEDED(device->CreateVertexShader(full->GetBufferPointer(), full->GetBufferSize(), nullptr, &fullVertex)) &&
			SUCCEEDED(device->CreatePixelShader(taa->GetBufferPointer(), taa->GetBufferSize(), nullptr, &taaPixel)) &&
			SUCCEEDED(device->CreatePixelShader(copy->GetBufferPointer(), copy->GetBufferSize(), nullptr, &copyPixel)) && SUCCEEDED(device->CreateBuffer(&b, nullptr, &taaConstants));
	}
	bool Frame(int x) override
	{
		pan += kPan;
		const float none[4]{};
		const auto [right, down] = smooths ? SceneJitter(static_cast<uint32_t>(pictures)) : std::pair{ 0.0f, 0.0f };
		++pictures;
		if ((apart && !layer && !Apart()) || (surfaces && !facing && !Surfaces()))
			return false;
		ID3D11RenderTargetView* targets[4] = { smooths || apart ? scene.Get() : picture.Get(), surfaces ? facing.Get() : velocity.Get(), material.Get(), velocity.Get() };
		context->OMSetRenderTargets(surfaces ? 4 : 2, targets, depth.Get());
		context->ClearRenderTargetView(velocity.Get(), none);
		context->ClearDepthStencilView(depth.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
		const D3D11_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		context->RSSetViewports(1, &viewport);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
		context->VSSetShader(vertex.Get(), nullptr, 0);
		context->PSSetShader(surfaces ? surfacePixel.Get() : pixel.Get(), nullptr, 0);
		context->VSSetConstantBuffers(0, 1, constants.GetAddressOf());
		context->PSSetConstantBuffers(0, 1, constants.GetAddressOf());
		for (auto& c : SceneDraws(width, height, pan, x, x - before))
		{
			c.jitter[0] = right;
			c.jitter[1] = down;
			Draw(c);
		}
		before = x;
		if (smooths && !Smooth(right, down))
			return false;
		if (apart)
		{
			context->OMSetRenderTargets(1, layer.GetAddressOf(), nullptr);
			context->ClearRenderTargetView(layer.Get(), none);
			context->OMSetBlendState(over.Get(), nullptr, ~0u);
			context->PSSetShader(panelPixel.Get(), nullptr, 0);
			Draw(ScenePanel(width, height));
			context->OMSetBlendState(nullptr, nullptr, ~0u);
			ID3D11ShaderResourceView* const reads[2] = { sceneRead.Get(), layerRead.Get() };
			ID3D11ShaderResourceView* const nothing[2]{};
			context->OMSetRenderTargets(1, picture.GetAddressOf(), nullptr);
			context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			context->VSSetShader(layVertex.Get(), nullptr, 0);
			context->PSSetShader(layPixel.Get(), nullptr, 0);
			context->PSSetShaderResources(0, 2, reads);
			context->Draw(3, 0);
			context->PSSetShaderResources(0, 2, nothing);
			return SUCCEEDED(chain->Present(0, 0));
		}
		targets[0] = picture.Get();
		context->OMSetRenderTargets(1, targets, nullptr);
		context->PSSetShader(panelPixel.Get(), nullptr, 0);
		Draw(ScenePanel(width, height));
		return SUCCEEDED(chain->Present(0, 0));
	}
	bool Resize(UINT w, UINT h) override
	{
		context->ClearState();
		picture.Reset();
		layer.Reset(); // of the old size
		facing.Reset();
		context->Flush();
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Targets(w, h);
	}

private:
	bool Surfaces()
	{
		const auto ps = SceneCode("SurfacePs", "ps_5_0");
		const auto target = [&](DXGI_FORMAT f, ComPtr<ID3D11RenderTargetView>& out) {
			const D3D11_TEXTURE2D_DESC d{ width, height, 1, 1, f, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0, 0 };
			ComPtr<ID3D11Texture2D> t;
			return SUCCEEDED(device->CreateTexture2D(&d, nullptr, &t)) && SUCCEEDED(device->CreateRenderTargetView(t.Get(), nullptr, out.ReleaseAndGetAddressOf()));
		};
		return ps && SUCCEEDED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, surfacePixel.ReleaseAndGetAddressOf())) &&
			target(DXGI_FORMAT_R10G10B10A2_UNORM, facing) && target(DXGI_FORMAT_B8G8R8A8_UNORM, material);
	}
	bool Apart()
	{
		const auto code = [](const char* entry, const char* profile) { return ShaderCode(kApartShader, sizeof(kApartShader) - 1u, entry, profile); };
		const auto vs = code("FullVs", "vs_5_0"), ps = code("LayPs", "ps_5_0");
		D3D11_BLEND_DESC b{};
		b.RenderTarget[0] = { TRUE, D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD, D3D11_COLOR_WRITE_ENABLE_ALL };
		const auto color = [&](ComPtr<ID3D11RenderTargetView>& target, ComPtr<ID3D11ShaderResourceView>& read) {
			const D3D11_TEXTURE2D_DESC d{ width, height, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0, 0 };
			ComPtr<ID3D11Texture2D> t;
			return SUCCEEDED(device->CreateTexture2D(&d, nullptr, &t)) && SUCCEEDED(device->CreateRenderTargetView(t.Get(), nullptr, target.ReleaseAndGetAddressOf())) &&
				SUCCEEDED(device->CreateShaderResourceView(t.Get(), nullptr, read.ReleaseAndGetAddressOf()));
		};
		return vs && ps && SUCCEEDED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, layVertex.ReleaseAndGetAddressOf())) &&
			SUCCEEDED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, layPixel.ReleaseAndGetAddressOf())) &&
			SUCCEEDED(device->CreateBlendState(&b, over.ReleaseAndGetAddressOf())) && color(scene, sceneRead) && color(layer, layerRead);
	}
	// The game's own anti-aliasing, and its picture on the back buffer. Which of the two did it is looked up in the picture
	bool Smooth(float right, float down)
	{
		const TaaConstants c{ { static_cast<float>(width), static_cast<float>(height), 0.0f, 0.0f }, { right / static_cast<float>(width), -down / static_cast<float>(height), 0.0f, 0.0f } };
		D3D11_MAPPED_SUBRESOURCE m{};
		if (FAILED(context->Map(taaConstants.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
			return false;
		std::memcpy(m.pData, &c, sizeof(c));
		context->Unmap(taaConstants.Get(), 0);
		const size_t now = pictures % 2u;
		ID3D11RenderTargetView* targets[2] = { kept[now].Get(), shown.Get() };
		ID3D11ShaderResourceView* const reads[4] = { sceneRead.Get(), keptRead[1u - now].Get(), velocityRead.Get(), depthRead.Get() };
		ID3D11ShaderResourceView* const nothing[4]{};
		context->OMSetRenderTargets(2, targets, nullptr);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		context->VSSetShader(fullVertex.Get(), nullptr, 0);
		context->PSSetShader(taaPixel.Get(), nullptr, 0);
		context->PSSetShaderResources(0, 4, reads);
		context->PSSetConstantBuffers(2, 1, taaConstants.GetAddressOf());
		context->Draw(3, 0);
		context->OMSetRenderTargets(1, picture.GetAddressOf(), nullptr);
		context->PSSetShaderResources(0, 4, nothing);
		context->PSSetShaderResources(0, 1, shownRead.GetAddressOf());
		context->PSSetShader(copyPixel.Get(), nullptr, 0);
		context->Draw(3, 0);
		context->PSSetShaderResources(0, 1, nothing);
		context->VSSetShader(vertex.Get(), nullptr, 0);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
		const D3D11_BOX corner{ width - 4u, height - 4u, 0u, width - 3u, height - 3u, 1u };
		ComPtr<ID3D11Resource> from;
		shown->GetResource(&from);
		context->CopySubresourceRegion(look.Get(), 0, 0, 0, 0, from.Get(), 0, &corner);
		if (FAILED(context->Map(look.Get(), 0, D3D11_MAP_READ, 0, &m)))
			return false;
		const auto* const pixel = static_cast<const uint8_t*>(m.pData);
		const bool own = pixel[0] > 200u && pixel[1] < 50u && pixel[2] > 200u;
		context->Unmap(look.Get(), 0);
		if (!own)
			replaced.emplace_back(right, down);
		return true;
	}
	void Draw(const SceneConstants& c)
	{
		D3D11_MAPPED_SUBRESOURCE m{};
		if (SUCCEEDED(context->Map(constants.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
		{
			std::memcpy(m.pData, &c, sizeof(c));
			context->Unmap(constants.Get(), 0);
		}
		context->Draw(4, 0);
	}
	bool Targets(UINT w, UINT h)
	{
		width = w;
		height = h;
		ComPtr<ID3D11Texture2D> back, v, z;
		D3D11_TEXTURE2D_DESC d{ w, h, 1, 1, DXGI_FORMAT_R16G16_FLOAT, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0, 0 };
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))) || FAILED(device->CreateRenderTargetView(back.Get(), nullptr, picture.ReleaseAndGetAddressOf())) ||
			FAILED(device->CreateTexture2D(&d, nullptr, &v)) || FAILED(device->CreateRenderTargetView(v.Get(), nullptr, velocity.ReleaseAndGetAddressOf())))
			return false;
		const auto color = [&](ComPtr<ID3D11RenderTargetView>& target, ComPtr<ID3D11ShaderResourceView>& read) {
			ComPtr<ID3D11Texture2D> t;
			return SUCCEEDED(device->CreateTexture2D(&d, nullptr, &t)) && SUCCEEDED(device->CreateRenderTargetView(t.Get(), nullptr, target.ReleaseAndGetAddressOf())) &&
				SUCCEEDED(device->CreateShaderResourceView(t.Get(), nullptr, read.ReleaseAndGetAddressOf()));
		};
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		if (smooths && (!color(scene, sceneRead) || !color(shown, shownRead) || !color(kept[0], keptRead[0]) || !color(kept[1], keptRead[1]) ||
				FAILED(device->CreateShaderResourceView(v.Get(), nullptr, velocityRead.ReleaseAndGetAddressOf()))))
			return false;
		const D3D11_TEXTURE2D_DESC one{ 1, 1, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, { 1, 0 }, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0 };
		if (smooths && FAILED(device->CreateTexture2D(&one, nullptr, look.ReleaseAndGetAddressOf())))
			return false;
		d.Format = DXGI_FORMAT_R32_TYPELESS;
		d.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
		D3D11_DEPTH_STENCIL_VIEW_DESC view{ DXGI_FORMAT_D32_FLOAT, D3D11_DSV_DIMENSION_TEXTURE2D };
		D3D11_SHADER_RESOURCE_VIEW_DESC readable{};
		readable.Format = DXGI_FORMAT_R32_FLOAT;
		readable.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
		readable.Texture2D.MipLevels = 1;
		return SUCCEEDED(device->CreateTexture2D(&d, nullptr, &z)) && SUCCEEDED(device->CreateDepthStencilView(z.Get(), &view, depth.ReleaseAndGetAddressOf())) &&
			(!smooths || SUCCEEDED(device->CreateShaderResourceView(z.Get(), &readable, depthRead.ReleaseAndGetAddressOf())));
	}
	const bool smooths;
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext> context;
	ComPtr<IDXGISwapChain1> chain;
	ComPtr<ID3D11RenderTargetView> picture, velocity;
	ComPtr<ID3D11DepthStencilView> depth;
	ComPtr<ID3D11VertexShader> vertex;
	ComPtr<ID3D11PixelShader> pixel, panelPixel;
	ComPtr<ID3D11Buffer> constants;
	// With anti-aliasing: the picture before it, what it shows and what it keeps
	ComPtr<ID3D11RenderTargetView> scene, shown, kept[2], layer, facing, material;
	ComPtr<ID3D11PixelShader> surfacePixel;
	ComPtr<ID3D11ShaderResourceView> sceneRead, shownRead, keptRead[2], velocityRead, depthRead, layerRead;
	ComPtr<ID3D11VertexShader> layVertex;
	ComPtr<ID3D11PixelShader> layPixel;
	ComPtr<ID3D11BlendState> over;
	ComPtr<ID3D11VertexShader> fullVertex;
	ComPtr<ID3D11PixelShader> taaPixel, copyPixel;
	ComPtr<ID3D11Buffer> taaConstants;
	ComPtr<ID3D11Texture2D> look;
	int pan = 0, before = 0;
};

class SceneGame12 final : public Game, public DebugMessages
{
public:
	// read: another queue reads the depth and the motion vectors while the picture is shown, as an engine's ambient light for the next picture does
	// pattern: the bar has one, so that its motion can be seen in the picture
	explicit SceneGame12(bool read = false, bool pattern = false) : elsewhere(read), marked(pattern) {}
	~SceneGame12() override
	{
		Wait(done);
	}
	bool apart = false; // the panel is drawn into a texture of its own from now on, and laid over the scene by the last pass
	bool lists = false; // from now on the panel is on a command list of its own, which another thread records, and goes over the picture with alpha
	bool surfaces = false; // from now on it draws which way everything faces, too
	bool Start(HWND window, UINT w, UINT h) override
	{
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(D3D12CreateDevice(Warp(factory.Get()).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
			return false;
		device.As(&messages);
		D3D12_COMMAND_QUEUE_DESC q{};
		D3D12_DESCRIPTOR_HEAP_DESC targets{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 }, depths{ D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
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
		d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
		d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		d.NumRenderTargets = 2;
		d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.RTVFormats[1] = DXGI_FORMAT_R16G16_FLOAT;
		d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		d.SampleDesc.Count = 1;
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&scenePso))))
			return false;
		const auto surface = SceneCode("SurfacePs", "ps_5_0");
		if (!surface)
			return false;
		auto four = d;
		four.PS = { surface->GetBufferPointer(), surface->GetBufferSize() };
		four.BlendState.RenderTarget[2].RenderTargetWriteMask = four.BlendState.RenderTarget[3].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		four.NumRenderTargets = 4;
		four.RTVFormats[1] = DXGI_FORMAT_R10G10B10A2_UNORM;
		four.RTVFormats[2] = DXGI_FORMAT_B8G8R8A8_UNORM;
		four.RTVFormats[3] = DXGI_FORMAT_R16G16_FLOAT;
		if (FAILED(device->CreateGraphicsPipelineState(&four, IID_PPV_ARGS(&surfacePso))))
			return false;
		d.PS = { panel->GetBufferPointer(), panel->GetBufferSize() };
		d.DepthStencilState = {};
		d.NumRenderTargets = 1;
		d.RTVFormats[1] = DXGI_FORMAT_UNKNOWN;
		d.DSVFormat = DXGI_FORMAT_UNKNOWN;
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&panelPso))))
			return false;
		if (elsewhere && !Other())
			return false;
		const auto chainDesc = ChainDesc(w, h);
		ComPtr<IDXGISwapChain1> c;
		return SUCCEEDED(factory->CreateSwapChainForHwnd(queue.Get(), window, &chainDesc, nullptr, nullptr, &c)) && SUCCEEDED(c.As(&chain)) && Targets(w, h);
	}
	bool Frame(int x) override
	{
		pan += kPan;
		const UINT i = chain->GetCurrentBackBufferIndex();
		if ((!Wait(used[i]) && !Went(HRESULT_FROM_WIN32(WAIT_TIMEOUT), "wait for the graphics card", device.Get())) || ((apart || lists) && !layer && !Apart()) || (surfaces && !facing && !Surfaces()))
			return false;
		allocators[i]->Reset();
		list->Reset(allocators[i].Get(), surfaces ? surfacePso.Get() : scenePso.Get());
		D3D12_RESOURCE_BARRIER b[2]{};
		b[0].Transition = { buffers[i].Get(), 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET };
		b[1].Transition = { velocity.Get(), 0, kReads, D3D12_RESOURCE_STATE_RENDER_TARGET };
		list->ResourceBarrier(2, b);
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		D3D12_CPU_DESCRIPTOR_HANDLE targets[2] = { heap->GetCPUDescriptorHandleForHeapStart(), heap->GetCPUDescriptorHandleForHeapStart() };
		targets[0].ptr += static_cast<SIZE_T>(i) * step;
		targets[1].ptr += static_cast<SIZE_T>(3) * step;
		const auto back = targets[0];
		if (apart || lists)
			targets[0].ptr = heap->GetCPUDescriptorHandleForHeapStart().ptr + static_cast<SIZE_T>(4) * step;
		const auto move = [&](const ComPtr<ID3D12Resource>& r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
			D3D12_RESOURCE_BARRIER t{};
			t.Transition = { r.Get(), 0, from, to };
			list->ResourceBarrier(1, &t);
		};
		constexpr auto kDrawn = D3D12_RESOURCE_STATE_RENDER_TARGET;
		if (elsewhere)
			move(depth, kReads, D3D12_RESOURCE_STATE_DEPTH_WRITE);
		if (apart || lists)
			move(own, kReads, kDrawn);
		std::thread beside;
		if (lists)
			beside = std::thread([&, back] { Panel(i, back); }); // at the same time as what follows
		const auto z = depthHeap->GetCPUDescriptorHandleForHeapStart();
		const float none[4]{};
		list->ClearRenderTargetView(targets[1], none, 0, nullptr);
		list->ClearDepthStencilView(z, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
		if (surfaces)
		{
			D3D12_CPU_DESCRIPTOR_HANDLE all[4] = { targets[0], heap->GetCPUDescriptorHandleForHeapStart(), heap->GetCPUDescriptorHandleForHeapStart(), targets[1] };
			all[1].ptr += static_cast<SIZE_T>(6) * step;
			all[2].ptr += static_cast<SIZE_T>(7) * step;
			move(facing, kReads, kDrawn);
			move(material, kReads, kDrawn);
			list->OMSetRenderTargets(4, all, FALSE, &z);
		}
		else
			list->OMSetRenderTargets(2, targets, FALSE, &z);
		const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		const D3D12_RECT rect{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
		list->RSSetViewports(1, &viewport);
		list->RSSetScissorRects(1, &rect);
		list->SetGraphicsRootSignature(root.Get());
		list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
		const auto draw = [&](const SceneConstants& c) {
			list->SetGraphicsRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
			list->DrawInstanced(4, 1, 0, 0);
		};
		for (auto& c : SceneDraws(width, height, pan, x, x - before))
		{
			c.marked = marked ? 1.0f : 0.0f;
			draw(c);
		}
		before = x;
		if (surfaces)
		{
			move(facing, kDrawn, kReads);
			move(material, kDrawn, kReads);
		}
		if (apart)
		{
			auto over = targets[0];
			over.ptr += step;
			move(own, kDrawn, kReads);
			move(layer, kReads, kDrawn);
			list->OMSetRenderTargets(1, &over, FALSE, nullptr);
			list->ClearRenderTargetView(over, none, 0, nullptr);
			list->SetPipelineState(overPso.Get());
			draw(ScenePanel(width, height));
			move(layer, kDrawn, kReads);
			ID3D12DescriptorHeap* const heaps[] = { reads.Get() };
			list->OMSetRenderTargets(1, &back, FALSE, nullptr);
			list->SetDescriptorHeaps(1, heaps);
			list->SetGraphicsRootSignature(layRoot.Get());
			list->SetPipelineState(layPso.Get());
			list->SetGraphicsRootDescriptorTable(0, reads->GetGPUDescriptorHandleForHeapStart());
			list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			list->DrawInstanced(3, 1, 0, 0);
		}
		else if (lists)
		{
			move(own, kDrawn, D3D12_RESOURCE_STATE_COPY_SOURCE);
			move(buffers[i], kDrawn, D3D12_RESOURCE_STATE_COPY_DEST);
			list->CopyResource(buffers[i].Get(), own.Get());
			move(buffers[i], D3D12_RESOURCE_STATE_COPY_DEST, kDrawn);
			move(own, D3D12_RESOURCE_STATE_COPY_SOURCE, kReads);
		}
		else
		{
			list->OMSetRenderTargets(1, targets, FALSE, nullptr);
			list->SetPipelineState(panelPso.Get());
			draw(ScenePanel(width, height));
		}
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		list->ResourceBarrier(lists ? 1u : 2u, lists ? b + 1 : b); // the other list still draws into the picture
		if (elsewhere)
			move(depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, kReads);
		list->Close();
		if (beside.joinable())
			beside.join();
		ID3D12CommandList* all[] = { list.Get(), panelList.Get() };
		if (elsewhere)
			queue->Wait(otherFence.Get(), done); // the last picture's reads
		queue->ExecuteCommandLists(lists ? 2u : 1u, all);
		if (elsewhere)
			Reads(i);
		const HRESULT hr = chain->Present(0, 0);
		queue->Signal(fence.Get(), ++done);
		used[i] = done;
		return Went(hr, "Present", device.Get());
	}
	bool Resize(UINT w, UINT h) override
	{
		if (!Wait(done))
			return false;
		for (auto& b : buffers)
			b.Reset();
		layer.Reset(); // of the old size
		facing.Reset();
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Targets(w, h);
	}

private:
	static constexpr auto kReads = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	void Panel(UINT i, D3D12_CPU_DESCRIPTOR_HANDLE back)
	{
		panelAllocators[i]->Reset();
		panelList->Reset(panelAllocators[i].Get(), listPso.Get());
		const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		const D3D12_RECT rect{ 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
		panelList->RSSetViewports(1, &viewport);
		panelList->RSSetScissorRects(1, &rect);
		panelList->OMSetRenderTargets(1, &back, FALSE, nullptr);
		panelList->SetGraphicsRootSignature(root.Get());
		panelList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		const SceneConstants c = ScenePanel(width, height);
		panelList->SetGraphicsRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
		panelList->DrawInstanced(6, 1, 0, 0);
		D3D12_RESOURCE_BARRIER t{};
		t.Transition = { buffers[i].Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT };
		panelList->ResourceBarrier(1, &t);
		panelList->Close();
	}
	bool Surfaces()
	{
		const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC t{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, DXGI_FORMAT_R10G10B10A2_UNORM, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
		auto target = heap->GetCPUDescriptorHandleForHeapStart();
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		target.ptr += static_cast<SIZE_T>(6) * step;
		for (auto* const r : { std::addressof(facing), std::addressof(material) })
		{
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &t, kReads, nullptr, IID_PPV_ARGS(r->ReleaseAndGetAddressOf()))))
				return false;
			device->CreateRenderTargetView(r->Get(), nullptr, target);
			target.ptr += step;
			t.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
		}
		return true;
	}
	bool Other()
	{
		constexpr char kShader[] = R"(
Texture2D<float> depth : register(t0); Texture2D<float2> velocity : register(t1); RWByteAddressBuffer sum : register(u0);
[numthreads(8, 8, 1)] void Cs(uint2 id : SV_DispatchThreadID)
{
	float all = 0;
	for (uint i = 0; i < 4; ++i)
		all += depth.Load(int3(id + uint2(i % 2, i / 2), 0)) + velocity.Load(int3(id + uint2(i % 2, i / 2), 0)).x;
	uint before;
	sum.InterlockedAdd(0, uint(all), before);
}
)";
		const auto code = ShaderCode(kShader, sizeof(kShader) - 1u, "Cs", "cs_5_0");
		const D3D12_DESCRIPTOR_RANGE range{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 };
		D3D12_ROOT_PARAMETER p[2]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p[0].DescriptorTable = { 1, &range };
		p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		const D3D12_COMMAND_QUEUE_DESC q{ D3D12_COMMAND_LIST_TYPE_COMPUTE };
		const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_DESC b{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		ComPtr<ID3DBlob> blob, error;
		if (!code || FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&otherRoot))) || FAILED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&other))) ||
			FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&otherViews))) || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&otherFence))) || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&drawn))) ||
			FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&sum))))
			return false;
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.pRootSignature = otherRoot.Get();
		d.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		for (auto& a : otherAllocators)
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a))))
				return false;
		return SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&otherPso))) &&
			SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, otherAllocators[0].Get(), nullptr, IID_PPV_ARGS(&otherList))) && SUCCEEDED(otherList->Close());
	}
	// On the other queue, after what the game's list has drawn and with nothing that waits for it before the next picture. Its list begins with a barrier
	// that names no texture, as some libraries' do
	void Reads(UINT i)
	{
		queue->Signal(drawn.Get(), done + 1u);
		other->Wait(drawn.Get(), done + 1u);
		otherAllocators[i]->Reset();
		otherList->Reset(otherAllocators[i].Get(), otherPso.Get());
		D3D12_RESOURCE_BARRIER none{};
		none.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
		otherList->ResourceBarrier(1, &none);
		ID3D12DescriptorHeap* const heaps[] = { otherViews.Get() };
		otherList->SetDescriptorHeaps(1, heaps);
		otherList->SetComputeRootSignature(otherRoot.Get());
		otherList->SetComputeRootDescriptorTable(0, otherViews->GetGPUDescriptorHandleForHeapStart());
		otherList->SetComputeRootUnorderedAccessView(1, sum->GetGPUVirtualAddress());
		otherList->Dispatch(width / 8u, height / 8u, 1);
		otherList->Close();
		ID3D12CommandList* lists[] = { otherList.Get() };
		other->ExecuteCommandLists(1, lists);
		other->Signal(otherFence.Get(), done + 1u);
	}
	bool Apart()
	{
		const auto code = [](const char* entry, const char* profile) { return ShaderCode(kApartShader, sizeof(kApartShader) - 1u, entry, profile); };
		const auto full = code("FullVs", "vs_5_0"), lay = code("LayPs", "ps_5_0"), vs = SceneCode("Vs", "vs_5_0"), panel = SceneCode("PanelPs", "ps_5_0"), corners = SceneCode("ListVs", "vs_5_0");
		const D3D12_DESCRIPTOR_RANGE range{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 };
		D3D12_ROOT_PARAMETER p{};
		p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p.DescriptorTable = { 1, &range };
		const D3D12_ROOT_SIGNATURE_DESC desc{ 1, &p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		const D3D12_DESCRIPTOR_HEAP_DESC views{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		ComPtr<ID3DBlob> blob, error;
		if (!full || !lay || !vs || !panel || !corners || FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(layRoot.ReleaseAndGetAddressOf()))) ||
			FAILED(device->CreateDescriptorHeap(&views, IID_PPV_ARGS(reads.ReleaseAndGetAddressOf()))))
			return false;
		D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
		d.pRootSignature = layRoot.Get();
		d.VS = { full->GetBufferPointer(), full->GetBufferSize() };
		d.PS = { lay->GetBufferPointer(), lay->GetBufferSize() };
		d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		d.SampleMask = UINT_MAX;
		d.RasterizerState = { D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE };
		d.RasterizerState.DepthClipEnable = TRUE;
		d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		d.NumRenderTargets = 1;
		d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc.Count = 1;
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(layPso.ReleaseAndGetAddressOf()))))
			return false;
		d.pRootSignature = root.Get();
		d.VS = { vs->GetBufferPointer(), vs->GetBufferSize() };
		d.PS = { panel->GetBufferPointer(), panel->GetBufferSize() };
		d.BlendState.RenderTarget[0] = { TRUE, FALSE, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD,
			D3D12_LOGIC_OP_NOOP, D3D12_COLOR_WRITE_ENABLE_ALL };
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(overPso.ReleaseAndGetAddressOf()))))
			return false;
		d.VS = { corners->GetBufferPointer(), corners->GetBufferSize() };
		if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(listPso.ReleaseAndGetAddressOf()))))
			return false;
		for (auto& a : panelAllocators)
			if (!a && FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
				return false;
		if (!panelList && (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, panelAllocators[0].Get(), nullptr, IID_PPV_ARGS(&panelList))) || FAILED(panelList->Close())))
			return false;
		const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_DESC t{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
		D3D12_CLEAR_VALUE clear{};
		clear.Format = t.Format;
		auto target = heap->GetCPUDescriptorHandleForHeapStart(), read = reads->GetCPUDescriptorHandleForHeapStart();
		target.ptr += static_cast<SIZE_T>(4) * device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		for (auto* const r : { std::addressof(own), std::addressof(layer) })
		{
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &t, kReads, &clear, IID_PPV_ARGS(r->ReleaseAndGetAddressOf()))))
				return false;
			device->CreateRenderTargetView(r->Get(), nullptr, target);
			device->CreateShaderResourceView(r->Get(), nullptr, read);
			target.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
			read.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		}
		return true;
	}
	bool Targets(UINT w, UINT h)
	{
		width = w;
		height = h;
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		for (UINT i = 0; i < 3u; ++i, at.ptr += step)
		{
			if (FAILED(chain->GetBuffer(i, IID_PPV_ARGS(&buffers[i]))))
				return false;
			device->CreateRenderTargetView(buffers[i].Get(), nullptr, at);
		}
		D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC d{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, DXGI_FORMAT_R16G16_FLOAT, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
		D3D12_CLEAR_VALUE clear{};
		clear.Format = d.Format;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, kReads, &clear, IID_PPV_ARGS(velocity.ReleaseAndGetAddressOf()))))
			return false;
		device->CreateRenderTargetView(velocity.Get(), nullptr, at);
		d.Format = DXGI_FORMAT_D32_FLOAT;
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		clear.Format = d.Format;
		clear.DepthStencil.Depth = 1.0f;
		if (elsewhere)
			d.Format = DXGI_FORMAT_R32_TYPELESS;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, elsewhere ? kReads : D3D12_RESOURCE_STATE_DEPTH_WRITE, &clear, IID_PPV_ARGS(depth.ReleaseAndGetAddressOf()))))
			return false;
		const D3D12_DEPTH_STENCIL_VIEW_DESC view{ DXGI_FORMAT_D32_FLOAT, D3D12_DSV_DIMENSION_TEXTURE2D };
		device->CreateDepthStencilView(depth.Get(), &view, depthHeap->GetCPUDescriptorHandleForHeapStart());
		if (elsewhere)
		{
			auto read = otherViews->GetCPUDescriptorHandleForHeapStart();
			D3D12_SHADER_RESOURCE_VIEW_DESC s{};
			s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			s.Texture2D.MipLevels = 1;
			s.Format = DXGI_FORMAT_R32_FLOAT;
			device->CreateShaderResourceView(depth.Get(), &s, read);
			read.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
			s.Format = DXGI_FORMAT_R16G16_FLOAT;
			device->CreateShaderResourceView(velocity.Get(), &s, read);
		}
		return true;
	}
	bool Wait(UINT64 value) { return Wait(fence.Get(), value) && Wait(otherFence.Get(), value); }
	static bool Wait(ID3D12Fence* which, UINT64 value)
	{
		if (!which || which->GetCompletedValue() >= value)
			return true;
		const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		which->SetEventOnCompletion(value, e);
		const bool ok = WaitForSingleObject(e, 5000) == WAIT_OBJECT_0;
		CloseHandle(e);
		return ok;
	}
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12DescriptorHeap> heap, depthHeap, reads;
	ComPtr<ID3D12CommandAllocator> allocators[3], panelAllocators[3];
	ComPtr<ID3D12GraphicsCommandList> list, panelList;
	ComPtr<ID3D12RootSignature> root, layRoot;
	ComPtr<ID3D12PipelineState> scenePso, panelPso, overPso, layPso, surfacePso, listPso;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12Resource> buffers[3], velocity, depth, own, layer, facing, material;
	ComPtr<IDXGISwapChain3> chain;
	const bool elsewhere;
	const bool marked;
	ComPtr<ID3D12CommandQueue> other;
	ComPtr<ID3D12CommandAllocator> otherAllocators[3];
	ComPtr<ID3D12GraphicsCommandList> otherList;
	ComPtr<ID3D12RootSignature> otherRoot;
	ComPtr<ID3D12PipelineState> otherPso;
	ComPtr<ID3D12DescriptorHeap> otherViews;
	ComPtr<ID3D12Fence> otherFence, drawn;
	ComPtr<ID3D12Resource> sum;
	UINT64 done = 0u, used[3]{};
	int pan = 0, before = 0;
};
