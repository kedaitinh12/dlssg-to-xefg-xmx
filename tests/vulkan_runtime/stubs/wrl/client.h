// The part of Microsoft::WRL::ComPtr the Windows-only sources use (tests/vulkan_runtime/check_syntax.sh).
#pragma once
#include "../Windows.h"
#include <cstddef>
#include <utility>

namespace Microsoft::WRL
{
	template <class T> class ComPtr;

	namespace Details
	{
		template <class T> class ComPtrRef
		{
		public:
			explicit ComPtrRef(ComPtr<T>* ptr) : ptr_(ptr) {}
			// Not const, as in the real header: the entries of { &one, &other } can't become pointers to a ComPtr there
			operator T**() { return ptr_->ReleaseAndGetAddressOf(); }
			operator void**() const { return reinterpret_cast<void**>(ptr_->ReleaseAndGetAddressOf()); }
			operator ComPtr<T>*() { ptr_->Reset(); return ptr_; }
			T** GetAddressOf() const { return ptr_->GetAddressOf(); }
			T** ReleaseAndGetAddressOf() const { return ptr_->ReleaseAndGetAddressOf(); }
		private:
			ComPtr<T>* ptr_;
		};
	}

	template <class T> class ComPtr
	{
	public:
		ComPtr() = default;
		ComPtr(std::nullptr_t) {}
		ComPtr(T* other) : ptr(other) { if (ptr) ptr->AddRef(); }
		ComPtr(const ComPtr& other) : ptr(other.ptr) { if (ptr) ptr->AddRef(); }
		ComPtr(ComPtr&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
		~ComPtr() { Reset(); }

		ComPtr& operator=(std::nullptr_t)
		{
			Reset();
			return *this;
		}

		ComPtr& operator=(T* other)
		{
			if (ptr != other)
				ComPtr(other).Swap(*this);
			return *this;
		}

		ComPtr& operator=(const ComPtr& other)
		{
			ComPtr(other).Swap(*this);
			return *this;
		}

		ComPtr& operator=(ComPtr&& other) noexcept
		{
			ComPtr(std::move(other)).Swap(*this);
			return *this;
		}

		T* Get() const { return ptr; }
		T* operator->() const { return ptr; }
		Details::ComPtrRef<T> operator&() { return Details::ComPtrRef<T>(this); }
		T* const* GetAddressOf() const { return &ptr; }
		T** GetAddressOf() { return &ptr; }
		T** ReleaseAndGetAddressOf()
		{
			Reset();
			return &ptr;
		}
		explicit operator bool() const { return ptr != nullptr; }

		template <class U> HRESULT As(ComPtr<U>* p) const
		{
			return ptr ? ptr->QueryInterface(__uuidof(U), reinterpret_cast<void**>(p->ReleaseAndGetAddressOf())) : E_FAIL;
		}
		template <class U> HRESULT As(Details::ComPtrRef<U> p) const
		{
			return ptr ? ptr->QueryInterface(__uuidof(U), static_cast<void**>(p)) : E_FAIL;
		}

		unsigned long Reset()
		{
			T* old = ptr;
			ptr = nullptr;
			return old ? old->Release() : 0;
		}

		void Swap(ComPtr& other) { std::swap(ptr, other.ptr); }

	private:
		T* ptr = nullptr;
	};

	template <class T> inline bool operator==(const ComPtr<T>& a, std::nullptr_t) { return a.Get() == nullptr; }
	template <class T> inline bool operator!=(const ComPtr<T>& a, std::nullptr_t) { return a.Get() != nullptr; }
	template <class T> inline bool operator==(std::nullptr_t, const ComPtr<T>& a) { return a.Get() == nullptr; }
	template <class T> inline bool operator!=(std::nullptr_t, const ComPtr<T>& a) { return a.Get() != nullptr; }
	template <class T, class U> inline bool operator==(const ComPtr<T>& a, const ComPtr<U>& b) { return a.Get() == b.Get(); }
	template <class T, class U> inline bool operator!=(const ComPtr<T>& a, const ComPtr<U>& b) { return a.Get() != b.Get(); }
}

template <class T> inline void** XefgPpvArgs(Microsoft::WRL::Details::ComPtrRef<T> ref) { return static_cast<void**>(ref); }
