#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A block of NGX parameters of the standalone's own: what the host calls this mod's DLSS-G exports with, and what UnityUpscalerBridge gets for its
// calls (front/UnityBridge.h). A number can be read as any other kind of number, as with NVIDIA's.

#include "../NGX.h"

#include <string>
#include <unordered_map>

namespace xemfg_standalone
{

class NgxParameters final : public NGXParameter
{
public:
	void Set(const char* name, unsigned long long v) override { Number(name, static_cast<double>(v), v); }
	void Set(const char* name, float v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, double v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, unsigned int v) override { Number(name, v, v); }
	void Set(const char* name, int v) override { Number(name, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* name, ID3D11Resource* v) override { Pointer(name, v); }
	void Set(const char* name, ID3D12Resource* v) override { Pointer(name, v); }
	void Set(const char* name, void* v) override { Pointer(name, v); }

	NGXResult Get(const char* name, unsigned long long* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, float* v) const override { return Real(name, v); }
	NGXResult Get(const char* name, double* v) const override { return Real(name, v); }
	NGXResult Get(const char* name, unsigned int* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, int* v) const override { return Whole(name, v); }
	NGXResult Get(const char* name, ID3D11Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, ID3D12Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, void** v) const override { return Object(name, v); }
	void Reset() override { values.clear(); }

private:
	struct Value
	{
		double real = 0.0;
		unsigned long long whole = 0u;
		void* object = nullptr;
		bool isObject = false;
	};
	void Number(const char* name, double real, unsigned long long whole) { values[name] = { real, whole, nullptr, false }; }
	void Pointer(const char* name, void* p) { values[name] = { 0.0, 0u, p, true }; }
	const Value* Find(const char* name) const
	{
		const auto it = values.find(name);
		return it == values.end() ? nullptr : &it->second;
	}
	template <class T> NGXResult Whole(const char* name, T* v) const
	{
		const Value* x = Find(name);
		if (!x || x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->whole);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Real(const char* name, T* v) const
	{
		const Value* x = Find(name);
		if (!x || x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->real);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Object(const char* name, T** v) const
	{
		const Value* x = Find(name);
		if (!x || !x->isObject)
			return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T*>(x->object);
		return NGX_SUCCESS;
	}
	std::unordered_map<std::string, Value> values;
};

} // namespace xemfg_standalone
