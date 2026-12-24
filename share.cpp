// Which textures Direct3D 11 and 12 can share on this device, in both directions
#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <initializer_list>
using Microsoft::WRL::ComPtr;
int main() {
  ComPtr<IDXGIFactory4> f; CreateDXGIFactory2(0, IID_PPV_ARGS(&f)); ComPtr<IDXGIAdapter> a; f->EnumWarpAdapter(IID_PPV_ARGS(&a));
  ComPtr<ID3D12Device> d12; printf("d3d12 %08lx\n", D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d12)));
  ComPtr<ID3D11Device> d11; ComPtr<ID3D11DeviceContext> c; D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0}, got{};
  printf("d3d11 %08lx\n", D3D11CreateDevice(a.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &d11, &got, &c)); printf("level %x\n", got);
  D3D11_FEATURE_DATA_D3D11_OPTIONS5 o{}; d11->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS5, &o, sizeof(o)); printf("shared resource tier %d\n", o.SharedResourceTier);
  ComPtr<ID3D11Device1> d1; d11.As(&d1);
  const DXGI_FORMAT formats[] = {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R16_FLOAT};
  for (DXGI_FORMAT x : formats) {
    printf("format %2d  12 to 11:", int(x));
    for (int flags : {0, 1, 4, 5, 0x20, 0x21, 0x24, 0x25}) {
      D3D12_HEAP_PROPERTIES h{}; h.Type = D3D12_HEAP_TYPE_DEFAULT; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = 360; d.Height = 202; d.DepthOrArraySize = d.MipLevels = 1; d.Format = x; d.SampleDesc.Count = 1; d.Flags = D3D12_RESOURCE_FLAGS(flags);
      ComPtr<ID3D12Resource> r; HRESULT hr = d12->CreateCommittedResource(&h, D3D12_HEAP_FLAG_SHARED, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)); const HRESULT made = hr; HANDLE n{}; ComPtr<ID3D11Texture2D> t;
      if (SUCCEEDED(hr)) hr = d12->CreateSharedHandle(r.Get(), nullptr, GENERIC_ALL, nullptr, &n); if (SUCCEEDED(hr)) hr = d1->OpenSharedResource1(n, IID_PPV_ARGS(&t)); if (n) CloseHandle(n);
      printf(" %02x:%s", flags, SUCCEEDED(hr) ? "ok" : FAILED(made) ? "not made" : hr == E_INVALIDARG ? "INVALID" : "error");
    }
    printf("\n           11 to 12:");
    for (UINT binds : {UINT(D3D11_BIND_SHADER_RESOURCE), UINT(D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET), UINT(D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS)}) for (UINT misc : {UINT(D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE), UINT(D3D11_RESOURCE_MISC_SHARED)}) {
      D3D11_TEXTURE2D_DESC d{360, 202, 1, 1, x, {1, 0}, D3D11_USAGE_DEFAULT, binds, 0, misc}; ComPtr<ID3D11Texture2D> t; HRESULT hr = d11->CreateTexture2D(&d, nullptr, &t); const HRESULT made = hr; HANDLE n{}; ComPtr<IDXGIResource1> res; ComPtr<ID3D12Resource> r;
      if (SUCCEEDED(hr)) hr = t.As(&res); if (SUCCEEDED(hr)) hr = (misc & D3D11_RESOURCE_MISC_SHARED_NTHANDLE) ? res->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &n) : res->GetSharedHandle(&n);
      if (SUCCEEDED(hr)) hr = d12->OpenSharedHandle(n, IID_PPV_ARGS(&r)); if (n && (misc & D3D11_RESOURCE_MISC_SHARED_NTHANDLE)) CloseHandle(n);
      printf(" bind %02x misc %03x:%s", binds, misc, SUCCEEDED(hr) ? "ok" : FAILED(made) ? "not made" : "error"); if (r) { const auto q = r->GetDesc(); printf("(flags %x)", q.Flags); }
    }
    printf("\n");
  }
}
