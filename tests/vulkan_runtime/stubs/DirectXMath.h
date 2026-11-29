// Minimal DirectXMath stub for Linux syntax checks (tests/vulkan_runtime/check_syntax.sh).
#pragma once
#include <cstddef>
#include <cstdint>

namespace DirectX
{
	struct XMFLOAT2 { float x, y; };
	struct XMFLOAT3 { float x, y, z; };
	struct XMFLOAT4 { float x, y, z, w; };
	struct XMFLOAT4X4
	{
		union
		{
			struct
			{
				float _11, _12, _13, _14;
				float _21, _22, _23, _24;
				float _31, _32, _33, _34;
				float _41, _42, _43, _44;
			};
			float m[4][4];
		};
	};

	struct XMVECTOR { float v[4]; };
	struct XMMATRIX { XMVECTOR r[4]; };

	using FXMVECTOR = const XMVECTOR&;
	using FXMMATRIX = const XMMATRIX&;
	using CXMMATRIX = const XMMATRIX&;

	inline XMVECTOR XMLoadFloat3(const XMFLOAT3*) { return {}; }
	inline XMVECTOR XMVector3Dot(FXMVECTOR, FXMVECTOR) { return {}; }
	inline bool XMScalarNearEqual(float, float, float) { return false; }
	inline XMMATRIX XMLoadFloat4x4(const XMFLOAT4X4*) { return {}; }
	inline void XMStoreFloat4x4(XMFLOAT4X4*, FXMMATRIX) {}
	inline XMMATRIX XMMatrixIdentity() { return {}; }
	inline XMMATRIX XMMatrixInverse(XMVECTOR*, FXMMATRIX) { return {}; }
	inline XMMATRIX XMMatrixMultiply(FXMMATRIX, CXMMATRIX) { return {}; }
	inline XMMATRIX XMMatrixTranspose(FXMMATRIX) { return {}; }
	inline XMMATRIX XMMatrixPerspectiveFovLH(float, float, float, float) { return {}; }
	inline XMMATRIX XMMatrixPerspectiveFovRH(float, float, float, float) { return {}; }
	inline XMVECTOR XMVectorSet(float x, float y, float z, float w) { return {{x, y, z, w}}; }
	inline XMVECTOR XMVector3TransformCoord(FXMVECTOR, FXMMATRIX) { return {}; }
	inline XMVECTOR XMVector4Transform(FXMVECTOR, FXMMATRIX) { return {}; }
	inline float XMVectorGetX(FXMVECTOR v) { return v.v[0]; }
	inline float XMVectorGetY(FXMVECTOR v) { return v.v[1]; }
	inline float XMVectorGetZ(FXMVECTOR v) { return v.v[2]; }
	inline float XMVectorGetW(FXMVECTOR v) { return v.v[3]; }
	inline float XMVectorGetByIndex(FXMVECTOR v, size_t i) { return v.v[i]; }
}
