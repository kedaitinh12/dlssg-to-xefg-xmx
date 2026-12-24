#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A game that is played by looking around with the mouse, for Frame Warp: the player stands in a round tower with a pattern on its wall, and
// a panel of the interface stands still on the screen. The hand on the mouse is made up as well: its counts go in with SendInput, as from a
// real mouse, and the game's picture has the ones of a while ago in it. Included by standalone_test.cpp.

#include "look_hand.h"

struct LookConstants
{
	float width, height, yaw, focal;
	float panel[4];
};

inline constexpr char kLookShader[] = R"(
cbuffer C : register(b0) { float2 size; float yaw; float focal; float4 box; };
float4 Vs(uint id : SV_VertexID) : SV_Position { return float4(float(id & 1) * 4 - 1, 1 - float(id >> 1) * 4, 0, 1); }
float Hash(uint2 p) { uint h = p.x * 374761393u + p.y * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return float((h ^ (h >> 16)) & 255u) / 255.0; }
float4 Ps(float4 at : SV_Position) : SV_Target
{
	const float2 p = at.xy - size * 0.5;
	float2 w = float2(atan(p.x / focal) + yaw + 40.0, p.y / length(float2(p.x, focal)) + 8.0) * focal / 8.0;
	if (all(at.xy > box.xy) && all(at.xy < box.zw))
		w = at.xy / 5.0;
	const uint2 c = uint2(w);
	const float2 f = smoothstep(0.0, 1.0, frac(w));
	const float v = lerp(lerp(Hash(c), Hash(c + uint2(1, 0)), f.x), lerp(Hash(c + uint2(0, 1)), Hash(c + uint2(1, 1)), f.x), f.y);
	return float4(lerp(float3(16, 32, 64), float3(240, 224, 192), v) / 255.0, 1.0);
}
)";

class LookGame11 final : public Game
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
		const auto vs = ShaderCode(kLookShader, sizeof(kLookShader) - 1u, "Vs", "vs_5_0"), ps = ShaderCode(kLookShader, sizeof(kLookShader) - 1u, "Ps", "ps_5_0");
		D3D11_BUFFER_DESC b{ sizeof(LookConstants), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
		if (!vs || !ps || FAILED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vertex)) ||
			FAILED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr, &pixel)) || FAILED(device->CreateBuffer(&b, nullptr, &constants)))
			return false;
		const auto d = ChainDesc(w, h);
		return SUCCEEDED(factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain)) && Target(w, h);
	}
	bool Frame(int) override
	{
		const double began = Now(), yaw = hand ? hand->At(began - kLookAge) * kLookPerCount : own;
		D3D11_MAPPED_SUBRESOURCE m{};
		if (SUCCEEDED(context->Map(constants.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)))
		{
			const LookConstants c{ static_cast<float>(width), static_cast<float>(height), static_cast<float>(yaw), static_cast<float>(LookFocal(height)),
				{ kLookPanel[0], kLookPanel[1], kLookPanel[2], kLookPanel[3] } };
			std::memcpy(m.pData, &c, sizeof(c));
			context->Unmap(constants.Get(), 0);
		}
		context->OMSetRenderTargets(1, target.GetAddressOf(), nullptr);
		const D3D11_VIEWPORT viewport{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		context->RSSetViewports(1, &viewport);
		context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		context->VSSetShader(vertex.Get(), nullptr, 0);
		context->PSSetShader(pixel.Get(), nullptr, 0);
		context->PSSetConstantBuffers(0, 1, constants.GetAddressOf());
		context->Draw(3, 0);
		shown.push_back({ Now(), yaw, began });
		if (mouseAt != 0.0)
			moved.push_back({ mouseAt, shown.back().at });
		mouseAt = 0.0;
		return SUCCEEDED(chain->Present(0, 0));
	}
	bool Resize(UINT w, UINT h) override
	{
		context->ClearState();
		target.Reset();
		context->Flush();
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Target(w, h);
	}

	// From here on it goes by what the mouse really does, as games do: the messages up to a picture are in it
	void Follow(HWND window)
	{
		own = hand->At(Now()) * kLookPerCount;
		hand.reset();
		const RAWINPUTDEVICE mouse{ 1, 2, 0, window };
		RegisterRawInputDevices(&mouse, 1, sizeof(mouse));
	}
	void Input(LPARAM l)
	{
		RAWINPUT raw{};
		UINT bytes = sizeof(raw);
		if (hand || GetRawInputData(reinterpret_cast<HRAWINPUT>(l), RID_INPUT, &raw, &bytes, sizeof(RAWINPUTHEADER)) == static_cast<UINT>(-1) || raw.header.dwType != RIM_TYPEMOUSE ||
			raw.data.mouse.lLastX == 0)
			return;
		own += raw.data.mouse.lLastX * kLookPerCount;
		if (mouseAt == 0.0) // when it moved, not when it was asked for
			mouseAt = Now() - static_cast<double>(static_cast<int32_t>(GetTickCount() - static_cast<DWORD>(GetMessageTime())));
	}

	struct Picture
	{
		double at, yaw, began;
	};
	std::vector<Picture> shown;
	std::vector<std::pair<double, double>> moved; // when the mouse moved, and when the first picture with it was shown
	double own = 0.0, mouseAt = 0.0;
	std::unique_ptr<Hand> hand;

private:
	bool Target(UINT w, UINT h)
	{
		width = w;
		height = h;
		ComPtr<ID3D11Texture2D> back;
		return SUCCEEDED(chain->GetBuffer(0, IID_PPV_ARGS(&back))) && SUCCEEDED(device->CreateRenderTargetView(back.Get(), nullptr, target.ReleaseAndGetAddressOf()));
	}
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext> context;
	ComPtr<IDXGISwapChain1> chain;
	ComPtr<ID3D11RenderTargetView> target;
	ComPtr<ID3D11VertexShader> vertex;
	ComPtr<ID3D11PixelShader> pixel;
	ComPtr<ID3D11Buffer> constants;
};
