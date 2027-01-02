// Hooks on the methods of D3D12OnVk's command lists, which share one vtable
#pragma once

#include "Platform.h"

#include <cstddef>
#include <mutex>
#include <string_view>
#include <utility>

namespace VtableHooks
{
	// Count methods of one interface. It's only ever installed once, readers need no lock
	template <size_t Count> class Class
	{
	public:
		using Hooks = std::pair<std::string_view, void*>[Count];

		// names: the interface's methods in slot order
		template <size_t Names> void Hook(void* object, const char* const (&names)[Names], const Hooks& hooks)
		{
			std::call_once(once, [&]
				{
					void** const vtable = *static_cast<void***>(object);
					size_t slots[Count]{};
					for (size_t m = 0; m < Count; m++)
					{
						while (names[slots[m]] != hooks[m].first)
							slots[m]++;
						original[m] = vtable[slots[m]];
					}
					for (size_t m = 0; m < Count; m++)
						vtable[slots[m]] = hooks[m].second;
				});
		}

		void* Original(size_t method) const { return original[method]; }

	private:
		std::once_flag once;
		void* original[Count]{};
	};
} // namespace VtableHooks
