// SPDX-License-Identifier: GPL-3.0-or-later
// See FindHudlessVk.h. Below, a picture is an image of the size and the format of the shown one
#include "FindHudlessVk.h"

#include "../Log.h"
#include "../hudless/FindHudless.h"
#include "../hudless/FindHudlessPolicy.h"
#include "../hudless/FindHudlessShared.h"

#include <MinHook.h>
#include <windows.h>

#if defined(_MSC_VER)
#include <intrin.h>
#define XEFG_RETURN_ADDRESS() _ReturnAddress()
#else
#define XEFG_RETURN_ADDRESS() __builtin_return_address(0)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
	using namespace find_hudless;

	// What is called for the mod's own copies
#define FIND_HUDLESS_VK_FNS(X)                                                                                                              \
	X(vkCmdPipelineBarrier) X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdCopyImageToBuffer) X(vkCmdFillBuffer) X(vkCreateImage)                \
	X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindImageMemory) X(vkCreateImageView)          \
	X(vkDestroyImageView) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) X(vkMapMemory)
	struct Functions
	{
#define X(name) PFN_##name name = nullptr;
		FIND_HUDLESS_VK_FNS(X)
#undef X
	};

	// The mod's own calls go through the hooks as well
	thread_local int tOwn = 0;
	struct Own
	{
		Own() noexcept { ++tOwn; }
		~Own() { --tOwn; }
		Own(const Own&) = delete;
		Own& operator=(const Own&) = delete;
	};

	template <class H> Id IdOf(H handle) noexcept { return (Id)handle; } // a pointer, or a number

	// The order of the channels and their bits, whatever they stand for. UNDEFINED: not one of those
	constexpr VkFormat PictureFormatVk(VkFormat f) noexcept
	{
		switch (f)
		{
		case VK_FORMAT_R8G8B8A8_UNORM:
		case VK_FORMAT_R8G8B8A8_SRGB:
		case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
		case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_R8G8B8A8_UNORM;
		case VK_FORMAT_B8G8R8A8_UNORM:
		case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
		case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
		case VK_FORMAT_R16G16B16A16_SFLOAT: return f;
		default: return VK_FORMAT_UNDEFINED;
		}
	}

	struct Image
	{
		VkImage image = VK_NULL_HANDLE;
		VkImageView view = VK_NULL_HANDLE;
		VkDeviceMemory memory = VK_NULL_HANDLE;
	};

	struct Gpu
	{
		VkDevice device = VK_NULL_HANDLE;
		VkPhysicalDeviceMemoryProperties memory{};
		Functions f;

		VkDeviceMemory Memory(const VkMemoryRequirements& needs, VkMemoryPropertyFlags must, VkMemoryPropertyFlags better) const noexcept
		{
			for (const VkMemoryPropertyFlags flags : { must | better, must })
				for (uint32_t i = 0u; i < memory.memoryTypeCount; ++i)
					if (needs.memoryTypeBits >> i & 1u && (memory.memoryTypes[i].propertyFlags & flags) == flags)
					{
						VkMemoryAllocateInfo info{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
						info.allocationSize = needs.size;
						info.memoryTypeIndex = i;
						VkDeviceMemory made = VK_NULL_HANDLE;
						if (f.vkAllocateMemory(device, &info, nullptr, &made) == VK_SUCCESS)
							return made;
					}
			return VK_NULL_HANDLE;
		}
		bool Make(Image& to, VkFormat format, uint32_t width, uint32_t height, bool seen) const noexcept
		{
			const Own own;
			VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
			info.imageType = VK_IMAGE_TYPE_2D;
			info.format = format;
			info.extent = { width, height, 1u };
			info.mipLevels = info.arrayLayers = 1u;
			info.samples = VK_SAMPLE_COUNT_1_BIT;
			info.tiling = VK_IMAGE_TILING_OPTIMAL;
			info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
			if (seen)
				info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
			Image made;
			VkMemoryRequirements needs{};
			VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
			view.viewType = VK_IMAGE_VIEW_TYPE_2D;
			view.format = format;
			view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			bool good = f.vkCreateImage(device, &info, nullptr, &made.image) == VK_SUCCESS;
			if (good)
			{
				f.vkGetImageMemoryRequirements(device, made.image, &needs);
				made.memory = Memory(needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u);
				view.image = made.image;
				good = made.memory && f.vkBindImageMemory(device, made.image, made.memory, 0u) == VK_SUCCESS &&
					(!seen || f.vkCreateImageView(device, &view, nullptr, &made.view) == VK_SUCCESS);
			}
			if (!good)
				Free(made);
			to = made;
			return good;
		}
		void Free(Image& i) const noexcept
		{
			const Own own;
			if (i.view)
				f.vkDestroyImageView(device, i.view, nullptr);
			if (i.image)
				f.vkDestroyImage(device, i.image, nullptr);
			if (i.memory)
				f.vkFreeMemory(device, i.memory, nullptr);
			i = {};
		}
	};

	VkImageMemoryBarrier Change(VkImage image, VkImageLayout from, VkAccessFlags written, VkImageLayout to, VkAccessFlags access) noexcept
	{
		return { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, written, access, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image,
			{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u } };
	}

	constexpr VkImageLayout kGeneral = VK_IMAGE_LAYOUT_GENERAL;
	constexpr VkImageSubresourceLayers kWhole{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };

	// ---- The comparison -----------------------------------------------------------------------------------------------------------------------

	// Both pictures go to a tiny one each, at the places that are looked at, and from there to memory that the CPU reads some frames later
	class Comparison
	{
	public:
		template <class F> void Collect(F&& f) noexcept
		{
			for (uint64_t i = kFlights; read_ && i-- > 0u;)
			{
				if (frame_ < i)
					continue;
				Flight& flight = flights_[(frame_ - i) % kFlights];
				const uint8_t* const at = read_ + (flight.frame % kFlights) * kFlight;
				// There's no fence of the game's to go by. The number is written after the pictures, and a look later all of that is there
				if (!flight.frame || *reinterpret_cast<const volatile uint32_t*>(at + 2u * kPicture) != static_cast<uint32_t>(flight.frame))
					continue;
				if (!std::exchange(flight.seen, true))
					continue;
				const Flight done = std::exchange(flight, {});
				const bool goesOn = compared_ && done.frame == compared_ + 1u && done.source == source_;
				compared_ = done.frame;
				source_ = done.source;
				f(places_.Compare(reinterpret_cast<const uint16_t*>(at), reinterpret_cast<const uint16_t*>(at + kPicture), goesOn), done.frame, done.source);
			}
		}

		bool Record(const Gpu& gpu, VkCommandBuffer command, VkImage bare, VkImage shown, uint32_t width, uint32_t height, uint32_t source) noexcept
		{
			if (failed_ || (!read_ && !Ensure(gpu)))
			{
				failed_ = true;
				return false;
			}
			const Own own;
			++frame_;
			flights_[frame_ % kFlights] = { frame_, source, false };
			const Functions& f = gpu.f;
			const VkImage from[2]{ bare, shown };
			VkImageMemoryBarrier b[4];
			for (uint32_t i = 0u; i < 2u; ++i)
			{
				b[i] = Change(from[i], kGeneral, VK_ACCESS_MEMORY_WRITE_BIT, kGeneral, VK_ACCESS_TRANSFER_READ_BIT);
				b[2u + i] = Change(small_[i].image, VK_IMAGE_LAYOUT_UNDEFINED, 0u, kGeneral, VK_ACCESS_TRANSFER_WRITE_BIT);
			}
			f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 4u, b);
			VkImageBlit blit{ kWhole, { {}, { static_cast<int32_t>(width), static_cast<int32_t>(height), 1 } }, kWhole,
				{ {}, { static_cast<int32_t>(kColumns), static_cast<int32_t>(kRows), 1 } } };
			for (uint32_t i = 0u; i < 2u; ++i)
			{
				f.vkCmdBlitImage(command, from[i], kGeneral, small_[i].image, kGeneral, 1u, &blit, VK_FILTER_NEAREST);
				b[i] = Change(small_[i].image, kGeneral, VK_ACCESS_TRANSFER_WRITE_BIT, kGeneral, VK_ACCESS_TRANSFER_READ_BIT);
			}
			f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, b);
			const VkDeviceSize at = (frame_ % kFlights) * kFlight;
			for (uint32_t i = 0u; i < 2u; ++i)
			{
				const VkBufferImageCopy copy{ at + i * kPicture, 0u, 0u, kWhole, {}, { kColumns, kRows, 1u } };
				f.vkCmdCopyImageToBuffer(command, small_[i].image, kGeneral, back_, 1u, &copy);
			}
			VkMemoryBarrier after{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT };
			f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &after, 0u, nullptr, 0u, nullptr);
			f.vkCmdFillBuffer(command, back_, at + 2u * kPicture, 4u, static_cast<uint32_t>(frame_));
			after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
			f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &after, 0u, nullptr, 0u, nullptr);
			return true;
		}

		void Skipped() noexcept { ++frame_; } // so the next one goes on from nothing
		bool Failed() const noexcept { return failed_; }

	private:
		static constexpr uint64_t kFlights = 8u;
		static constexpr size_t kPicture = size_t{ kPlaces } * 8u, kFlight = 2u * kPicture + 64u;
		struct Flight { uint64_t frame = 0u; uint32_t source = 0u; bool seen = false; };

		bool Ensure(const Gpu& gpu) noexcept
		{
			const Own own;
			for (Image& i : small_)
				if (!gpu.Make(i, VK_FORMAT_R16G16B16A16_SFLOAT, kColumns, kRows, false))
					return false;
			VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
			info.size = kFlights * kFlight;
			info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
			if (gpu.f.vkCreateBuffer(gpu.device, &info, nullptr, &back_) != VK_SUCCESS)
				return false;
			VkMemoryRequirements needs{};
			gpu.f.vkGetBufferMemoryRequirements(gpu.device, back_, &needs);
			const VkDeviceMemory memory = gpu.Memory(needs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
			void* mapped = nullptr;
			if (!memory || gpu.f.vkBindBufferMemory(gpu.device, back_, memory, 0u) != VK_SUCCESS ||
				gpu.f.vkMapMemory(gpu.device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS || !mapped)
				return false;
			std::memset(mapped, 0, kFlights * kFlight);
			read_ = static_cast<const uint8_t*>(mapped);
			return true;
		}

		Image small_[2];
		VkBuffer back_ = VK_NULL_HANDLE;
		const uint8_t* read_ = nullptr;
		Places places_;
		uint64_t frame_ = 0u, compared_ = 0u; // count from 1
		uint32_t source_ = 0u;
		Flight flights_[kFlights]{};
		bool failed_ = false;
	};

	// ---- What is known of the game's ----------------------------------------------------------------------------------------------------------

	struct Facts // of an image
	{
		uint32_t width = 0u, height = 0u;
		VkFormat format = VK_FORMAT_UNDEFINED; // PictureFormatVk's
		bool readable = false;                 // can be copied from
	};
	struct PipelineFacts
	{
		Pipeline is;
		bool depthLater = false, viewLater = false, cutLater = false; // the command buffer says it
		VkViewport view{};
		VkRect2D cut{};
	};
	struct Pass
	{
		struct Part { uint32_t color = VK_ATTACHMENT_UNUSED; bool depth = false; };
		struct Attachment { VkAttachmentLoadOp load; VkImageLayout before, after; };
		std::vector<Part> parts;
		std::vector<Attachment> attachments;
	};
	struct Frame // a framebuffer
	{
		std::vector<VkImageView> views;
	};

	template <class V> class Known
	{
	public:
		void Put(Id id, V value)
		{
			std::unique_lock guard(lock_);
			map_[id] = std::move(value);
		}
		void Forget(Id id)
		{
			std::unique_lock guard(lock_);
			map_.erase(id);
		}
		template <class F> bool With(Id id, F&& f) const
		{
			std::shared_lock guard(lock_);
			const auto at = map_.find(id);
			if (at == map_.end())
				return false;
			f(at->second);
			return true;
		}

	private:
		mutable std::shared_mutex lock_;
		std::unordered_map<Id, V> map_;
	};

	constexpr Id kInherited = 1u; // in a secondary command buffer: what the pass draws into that it is run in

	// What a command buffer does to the pictures that count. Only who records it writes it, and who hands it to a queue reads it after that
	struct Record
	{
		static constexpr uint32_t kTouched = 8u, kCopies = 4u;
		struct Touched { VkImage picture = VK_NULL_HANDLE; bool over = false; };

		bool own = false, inherits = false, inPass = false, hasDepth = false, wants = false, views = false, cuts = false;
		int depthTest = -1; // as it was last set, if the pipelines leave it open
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkImage target = VK_NULL_HANDLE; // that is drawn into, if it counts
		VkViewport view{};
		VkRect2D cut{};
		uint64_t key = 0u;  // of the pass
		uint32_t saw = 0u;  // in it: 1 something over the whole picture, 2 interface
		uint32_t passes = 0u;
		Touched touched[kTouched];
		uint32_t touchedCount = 0u, copies = 0u;
		// The pass that it is in
		VkRenderPass pass = VK_NULL_HANDLE;
		std::vector<VkImage> images;
		uint32_t part = 0u;
		std::vector<Note> notes;

		void Begin() noexcept
		{
			own = inherits = inPass = hasDepth = wants = views = cuts = false;
			depthTest = -1;
			pipeline = VK_NULL_HANDLE;
			target = VK_NULL_HANDLE;
			saw = passes = touchedCount = copies = part = 0u;
			pass = VK_NULL_HANDLE;
			images.clear();
			notes.clear();
		}
		Touched* Of(VkImage picture) noexcept
		{
			for (uint32_t i = 0u; i < touchedCount; ++i)
				if (touched[i].picture == picture)
					return &touched[i];
			if (touchedCount == kTouched)
				return nullptr;
			touched[touchedCount] = { picture, false };
			return &touched[touchedCount++];
		}
		void Add(What what, Id picture, uint32_t copy = 0u, Id from = 0u)
		{
			if (!notes.empty() && copy == 0u && !from && notes.back().what == what && notes.back().picture == picture && what != What::Finished)
				return;
			if (notes.size() < 4096u)
				notes.push_back({ what, copy, picture, from });
		}
	};
	// Where one is stays the same as long as the dll is there
	class Records
	{
	public:
		Record* Of(VkCommandBuffer command, bool make)
		{
			thread_local VkCommandBuffer lastCommand = VK_NULL_HANDLE;
			thread_local Record* last = nullptr;
			if (command == lastCommand)
				return last;
			Shard& s = shards_[(IdOf(command) >> 6u ^ IdOf(command) >> 12u) % std::size(shards_)];
			Record* found = nullptr;
			{
				std::shared_lock guard(s.lock);
				if (const auto at = s.map.find(command); at != s.map.end())
					found = at->second.get();
			}
			if (!found && make)
			{
				std::unique_lock guard(s.lock);
				auto& at = s.map[command];
				if (!at)
					at = std::make_unique<Record>();
				found = at.get();
			}
			if (found)
			{
				lastCommand = command;
				last = found;
			}
			return found;
		}

	private:
		struct Shard
		{
			std::shared_mutex lock;
			std::unordered_map<VkCommandBuffer, std::unique_ptr<Record>> map;
		};
		Shard shards_[16];
	};

	// The mod's copies. All of it goes to the game's one queue, so what is written again waits for who read it
	class Copies
	{
	public:
		VkImage Hand(const Gpu& gpu, uint32_t& copy) noexcept
		{
			std::scoped_lock guard(lock_);
			if (format_ == VK_FORMAT_UNDEFINED || inFrame_ >= kInFrame)
				return VK_NULL_HANDLE;
			Slot* best = nullptr;
			for (Slot& s : slots_)
				if (s.image.image && s.frame + kStays <= frame_ && (!best || s.frame < best->frame))
					best = &s;
			if (!best)
				for (Slot& s : slots_)
					if (!s.image.image)
					{
						if (!gpu.Make(s.image, format_, width_, height_, true))
							return VK_NULL_HANDLE;
						best = &s;
						break;
					}
			if (!best)
				return VK_NULL_HANDLE;
			++inFrame_;
			best->frame = frame_;
			best->copy = copy = ++count_;
			return best->image.image;
		}
		bool Has(uint32_t copy) noexcept
		{
			std::scoped_lock guard(lock_);
			return copy && std::any_of(slots_, slots_ + kMost, [=](const Slot& s) { return s.copy == copy; });
		}
		Image Use(uint32_t copy) noexcept
		{
			std::scoped_lock guard(lock_);
			for (Slot& s : slots_)
				if (copy && s.copy == copy)
				{
					s.frame = frame_;
					return s.image;
				}
			return {};
		}
		void Shown(const Gpu& gpu) noexcept
		{
			std::scoped_lock guard(lock_);
			++frame_;
			inFrame_ = 0u;
			for (auto& [image, frame] : old_)
				if (frame + kGone <= frame_)
					gpu.Free(image);
			std::erase_if(old_, [](const auto& o) { return !o.first.image; });
		}
		void Size(uint32_t width, uint32_t height, VkFormat format)
		{
			std::scoped_lock guard(lock_);
			for (Slot& s : slots_)
			{
				if (s.image.image)
					old_.emplace_back(s.image, frame_);
				s = {};
			}
			width_ = width;
			height_ = height;
			format_ = format;
		}

	private:
		static constexpr uint32_t kMost = 12u, kInFrame = 4u;
		static constexpr uint64_t kStays = 3u, kGone = 32u; // far behind the GPU
		struct Slot { Image image; uint32_t copy = 0u; uint64_t frame = 0u; };

		std::mutex lock_;
		Slot slots_[kMost];
		std::vector<std::pair<Image, uint64_t>> old_;
		uint64_t frame_ = kStays;
		uint32_t count_ = 0u, inFrame_ = 0u, width_ = 0u, height_ = 0u;
		VkFormat format_ = VK_FORMAT_UNDEFINED;
	};

	// Which passes have interface in them is only known after them, so the one of the frame before tells
	class Passes
	{
	public:
		// over: the bits of Record::saw that count as drawn over the scene
		bool MayHave(uint64_t key, uint32_t over) noexcept
		{
			std::scoped_lock guard(lock_);
			const auto at = std::find_if(seen_.begin(), seen_.end(), [=](const Seen& s) { return s.key == key; });
			return at == seen_.end() || (at->saw & over);
		}
		void Put(uint64_t key, uint32_t saw) noexcept
		{
			std::scoped_lock guard(lock_);
			auto at = std::find_if(seen_.begin(), seen_.end(), [=](const Seen& s) { return s.key == key; });
			if (at == seen_.end())
				at = seen_.begin() + next_++ % seen_.size();
			*at = { key, saw };
		}

	private:
		struct Seen { uint64_t key = 0u; uint32_t saw = 0u; };
		std::mutex lock_;
		std::array<Seen, 64> seen_{};
		size_t next_ = 0u;
	};

	// There from the first hook to the end of the process
	struct All
	{
		Gpu gpu; // set before there are hooks
		std::shared_mutex lock; // of what follows
		Pictures order;
		Trial trial;
		Comparison comparison;
		uint32_t width = 0u, height = 0u, toldTimes = 0u;
		VkFormat format = VK_FORMAT_UNDEFINED;

		Known<Facts> images;
		Known<VkImage> views;
		Known<PipelineFacts> pipelines;
		Known<Pass> passes;
		Known<Frame> frames;
		Records records;
		Copies copies;
		Passes seen;
	};
	All& Everything()
	{
		static All& all = *new All;
		return all;
	}

	std::atomic<uint64_t> gSize{ 0u }, gUntil{ 0u };
	std::atomic<uint32_t> gSource{ kNoSource };
	std::atomic<bool> gHooked{ false };

	constexpr uint64_t Packed(uint32_t width, uint32_t height, VkFormat format) noexcept
	{
		return static_cast<uint64_t>(width) << 48u | static_cast<uint64_t>(height & 65535u) << 32u | static_cast<uint32_t>(format);
	}
	bool Active() noexcept { return gSize.load(std::memory_order_relaxed) != 0u && GetTickCount64() < gUntil.load(std::memory_order_relaxed); }
	uint32_t Width() noexcept { return static_cast<uint32_t>(gSize.load(std::memory_order_relaxed) >> 48u); }
	uint32_t Height() noexcept { return static_cast<uint32_t>(gSize.load(std::memory_order_relaxed) >> 32u) & 65535u; }

	// What is done to it matters, and it is to be copied. One of a swap chain isn't among the images that were made: it only counts once it was shown
	struct Role { bool counts = false, wants = false; };
	Role RoleOf(VkImage picture, bool over)
	{
		All& all = Everything();
		if (!picture)
			return {};
		bool readable = true, fits = true;
		all.images.With(IdOf(picture), [&](const Facts& f) {
			fits = Packed(f.width, f.height, f.format) == gSize.load(std::memory_order_relaxed);
			readable = f.readable;
		});
		if (!fits)
			return {};
		const uint32_t source = gSource.load(std::memory_order_relaxed);
		std::shared_lock guard(all.lock);
		const bool chained = all.order.Chained(IdOf(picture));
		if (source == kNoSource)
			return { chained, false };
		if (OverOnly(source))
			return { chained, chained && over && readable };
		const bool side = all.order.Side(IdOf(picture), source - kSide);
		return { chained || side, side && readable };
	}
	bool Fits(VkImage picture)
	{
		bool fits = false;
		Everything().images.With(IdOf(picture), [&](const Facts& f) { fits = Packed(f.width, f.height, f.format) == gSize.load(std::memory_order_relaxed); });
		if (fits)
			return true;
		return RoleOf(picture, false).counts;
	}

	// The command buffer's, if it counts now
	Record* Recording(VkCommandBuffer command) noexcept
	{
		if (tOwn || !Active())
			return nullptr;
		Record* const r = Everything().records.Of(command, false);
		return r && !r->own ? r : nullptr;
	}

	// Copies picture into one of the mod's. Its number, 0: there's none free, or it can't be done here
	uint32_t Keep(VkCommandBuffer command, Record& r, VkImage picture, VkImageLayout layout)
	{
		if (r.inPass || r.inherits || r.copies >= Record::kCopies || layout == VK_IMAGE_LAYOUT_UNDEFINED || layout == VK_IMAGE_LAYOUT_PREINITIALIZED)
			return 0u;
		All& all = Everything();
		const Own own;
		uint32_t copy = 0u;
		const VkImage to = all.copies.Hand(all.gpu, copy);
		if (!to)
			return 0u;
		const Functions& f = all.gpu.f;
		constexpr VkAccessFlags kAny = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		const VkImageMemoryBarrier before[2]{ Change(picture, layout, VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT),
			Change(to, VK_IMAGE_LAYOUT_UNDEFINED, 0u, kGeneral, VK_ACCESS_TRANSFER_WRITE_BIT) };
		f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, before);
		const VkImageCopy region{ kWhole, {}, kWhole, {}, { Width(), Height(), 1u } };
		f.vkCmdCopyImage(command, picture, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, kGeneral, 1u, &region);
		const VkImageMemoryBarrier after[2]{ Change(picture, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0u, layout, kAny),
			Change(to, kGeneral, VK_ACCESS_TRANSFER_WRITE_BIT, kGeneral, VK_ACCESS_MEMORY_READ_BIT) };
		f.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 0u, nullptr, 0u, nullptr, 2u, after);
		++r.copies;
		return copy;
	}

	uint32_t OverBits() noexcept { return gSource.load(std::memory_order_relaxed) == kOverWash ? 2u : 3u; }

	// ---- Passes -------------------------------------------------------------------------------------------------------------------------------

	// Before the pass begins
	void Enter(VkCommandBuffer command, Record& r, VkImage picture, bool depth, VkAttachmentLoadOp load, VkImageLayout layout, uint64_t key)
	{
		r.target = VK_NULL_HANDLE;
		r.hasDepth = depth;
		r.saw = 0u;
		const Role role = RoleOf(picture, true);
		if (role.counts)
		{
			r.target = picture;
			r.wants = role.wants;
			r.key = (key ^ ++r.passes) * 0x9e3779b97f4a7c15ull | 1u;
			Record::Touched* const t = r.Of(picture);
			if (load == VK_ATTACHMENT_LOAD_OP_CLEAR || load == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
			{
				r.Add(What::Scene, IdOf(picture));
				if (t)
					t->over = false;
			}
			else if (role.wants && t && !t->over && Everything().seen.MayHave(r.key, OverBits()))
				if (const uint32_t copy = Keep(command, r, picture, layout))
					r.Add(What::Kept, IdOf(picture), copy);
		}
		r.inPass = true;
	}
	void Leave(Record& r)
	{
		if (r.target && !r.inherits)
			Everything().seen.Put(r.key, r.saw);
		r.target = VK_NULL_HANDLE;
		r.inPass = false;
	}

	void OnDraw(VkCommandBuffer command, uint32_t vertices, uint32_t instances, bool indirect) noexcept
	{
		Record* const r = Recording(command);
		if (!r || (!r->target && !r->inherits))
			return;
		try
		{
			PipelineFacts p;
			Everything().pipelines.With(IdOf(r->pipeline), [&](const PipelineFacts& f) { p = f; });
			if (p.depthLater)
				p.is.depth = r->depthTest > 0;
			VkViewport view = p.is.known && !p.viewLater ? p.view : r->view;
			const VkRect2D cut = p.is.known && !p.cutLater ? p.cut : r->cut;
			if (view.height < 0.0f) // upside down, as Direct3D has it
			{
				view.y += view.height;
				view.height = -view.height;
			}
			const float w = static_cast<float>(Width()), h = static_cast<float>(Height());
			Call call{ vertices, instances, indirect, r->hasDepth, false };
			call.whole = view.x <= 0.01f && view.y <= 0.01f && view.x + view.width >= w - 0.01f && view.y + view.height >= h - 0.01f && cut.offset.x <= 0 && cut.offset.y <= 0 &&
				cut.offset.x + static_cast<int64_t>(cut.extent.width) >= Width() && cut.offset.y + static_cast<int64_t>(cut.extent.height) >= Height();
			const Draw kind = KindOf(p.is, call);
			if (kind == Draw::Nothing)
				return;
			const uint32_t bit = kind == Draw::Interface ? 2u : kind == Draw::Wash ? 1u : 0u;
			r->saw |= bit;
			if (!r->inherits)
				if (Record::Touched* const t = r->Of(r->target); t && ((bit & OverBits()) || !bit))
					t->over = bit != 0u;
			r->Add(kind == Draw::Scene ? What::Scene : kind == Draw::Wash ? What::Wash : What::Interface, r->inherits ? kInherited : IdOf(r->target));
		}
		catch (...)
		{
		}
	}

	// The picture's last writes are done. Outside of a pass
	void OnFinished(VkCommandBuffer command, Record& r, VkImage picture, VkImageLayout layout, bool byShader)
	{
		if (!Fits(picture))
			return;
		const Role role = RoleOf(picture, false);
		Record::Touched* const t = r.Of(picture);
		if (byShader)
		{
			r.Add(What::Scene, IdOf(picture));
			if (t)
				t->over = false;
		}
		const uint32_t copy = role.wants && t && !t->over ? Keep(command, r, picture, layout) : 0u;
		r.Add(What::Finished, IdOf(picture), copy);
	}

	// Into picture, from another image or from none. whole: nothing of it stays
	void OnWritten(Record& r, VkImage to, VkImage from, bool whole)
	{
		if (!Fits(to))
			return;
		Record::Touched* const t = r.Of(to);
		if (t)
			t->over = !whole;
		if (whole && from && Fits(from))
			r.Add(What::Copied, IdOf(to), 0u, IdOf(from));
		else
			r.Add(whole ? What::Scene : What::Interface, IdOf(to));
	}
	bool Whole(const VkOffset3D& at, const VkExtent3D& size) noexcept { return at.x == 0 && at.y == 0 && size.width >= Width() && size.height >= Height(); }
	bool Whole(const VkOffset3D (&at)[2]) noexcept
	{
		return (std::min)(at[0].x, at[1].x) <= 0 && (std::min)(at[0].y, at[1].y) <= 0 && (std::max)(at[0].x, at[1].x) >= static_cast<int32_t>(Width()) &&
			(std::max)(at[0].y, at[1].y) >= static_cast<int32_t>(Height());
	}
	bool Same(const VkOffset3D (&a)[2], const VkOffset3D (&b)[2]) noexcept // the same size, and not turned over
	{
		return a[1].x - a[0].x == b[1].x - b[0].x && a[1].y - a[0].y == b[1].y - b[0].y;
	}

	template <class Barrier> void OnBarrier(VkCommandBuffer command, Record& r, const Barrier& b, VkAccessFlags2 written)
	{
		if (r.inPass || r.inherits || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex || b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
			!(b.subresourceRange.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT))
			return;
		constexpr VkAccessFlags2 kShader = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		const bool drawn = b.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL || b.oldLayout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL ||
			(b.oldLayout == kGeneral && (written & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
		const bool byShader = b.oldLayout == kGeneral && (written & kShader);
		// From one pass to the next it goes on
		if ((drawn && b.newLayout != b.oldLayout) || byShader || (drawn && b.oldLayout == kGeneral))
			OnFinished(command, r, b.image, b.oldLayout, byShader && !drawn);
	}

	// ---- The hooks ----------------------------------------------------------------------------------------------------------------------------

	// One function of the driver, under up to two names. T::On gets the one that was there and its arguments
	// A driver may be made of these itself: Mesa's render passes are its dynamic rendering, and its older calls are its newer ones. What one of them
	// calls is a part of it, and nothing that the game does
	thread_local bool tWithin = false;
	struct Within
	{
		Within() noexcept { tWithin = true; }
		~Within() { tWithin = false; }
		Within(const Within&) = delete;
		Within& operator=(const Within&) = delete;
	};
	template <class T, class F> struct Hook;
	template <class T, class R, class... A> struct Hook<T, R(VKAPI_PTR*)(A...)>
	{
		using Was = R(VKAPI_PTR*)(A...);
		static inline Was was[2]{};
		template <int I> static VKAPI_ATTR R VKAPI_CALL Call(A... a)
		{
			if (tWithin)
				return was[I](a...);
			const Within within;
			if constexpr (requires { T::kCaller; })
				return T::On(was[I], XEFG_RETURN_ADDRESS(), a...);
			else
				return T::On(was[I], a...);
		}
	};

	struct Begin
	{
		static constexpr bool kCaller = true;
		static VkResult On(PFN_vkBeginCommandBuffer next, const void* caller, VkCommandBuffer command, const VkCommandBufferBeginInfo* info)
		{
			const VkResult result = next(command, info);
			if (tOwn || result != VK_SUCCESS)
				return result;
			try
			{
				Record& r = *Everything().records.Of(command, true);
				r.Begin();
				r.own = Ours(caller);
				if (info && info->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT && info->pInheritanceInfo)
				{
					r.inherits = true;
					if (info->pInheritanceInfo->renderPass)
						Everything().passes.With(IdOf(info->pInheritanceInfo->renderPass), [&](const Pass& p) {
							r.hasDepth = info->pInheritanceInfo->subpass < p.parts.size() && p.parts[info->pInheritanceInfo->subpass].depth;
						});
					else
						for (auto* at = static_cast<const VkBaseInStructure*>(info->pInheritanceInfo->pNext); at; at = at->pNext)
							if (at->sType == VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO)
								r.hasDepth = reinterpret_cast<const VkCommandBufferInheritanceRenderingInfo*>(at)->depthAttachmentFormat != VK_FORMAT_UNDEFINED;
				}
			}
			catch (...)
			{
			}
			return result;
		}
	};

	void EnterPart(VkCommandBuffer command, Record& r, bool first)
	{
		Everything().passes.With(IdOf(r.pass), [&](const Pass& p) {
			if (r.part >= p.parts.size())
				return;
			const Pass::Part part = p.parts[r.part];
			const bool known = part.color < r.images.size() && part.color < p.attachments.size();
			const Pass::Attachment a = known ? p.attachments[part.color] : Pass::Attachment{};
			// Between the parts of a pass nothing can be copied
			r.inPass = !first;
			Enter(command, r, known ? r.images[part.color] : VK_NULL_HANDLE, part.depth, first ? a.load : VK_ATTACHMENT_LOAD_OP_LOAD, a.before, IdOf(r.pass));
		});
		r.inPass = true;
	}
	void OnBeginPass(VkCommandBuffer command, const VkRenderPassBeginInfo* info) noexcept
	{
		Record* const r = info ? Recording(command) : nullptr;
		if (!r)
			return;
		try
		{
			All& all = Everything();
			r->pass = info->renderPass;
			r->part = 0u;
			r->images.clear();
			const auto add = [&](VkImageView view) {
				VkImage image = VK_NULL_HANDLE;
				all.views.With(IdOf(view), [&](VkImage i) { image = i; });
				r->images.push_back(image);
			};
			all.frames.With(IdOf(info->framebuffer), [&](const Frame& f) {
				for (const VkImageView view : f.views)
					add(view);
			});
			for (auto* at = static_cast<const VkBaseInStructure*>(info->pNext); at; at = at->pNext)
				if (at->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO)
				{
					const auto& given = *reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(at);
					r->images.clear();
					for (uint32_t i = 0u; i < given.attachmentCount; ++i)
						add(given.pAttachments[i]);
				}
			EnterPart(command, *r, true);
		}
		catch (...)
		{
			r->inPass = true;
		}
	}
	void OnNextPart(VkCommandBuffer command) noexcept
	{
		Record* const r = Recording(command);
		if (!r || r->inherits)
			return;
		try
		{
			Leave(*r);
			++r->part;
			EnterPart(command, *r, false);
		}
		catch (...)
		{
		}
	}
	void OnEndPass(VkCommandBuffer command) noexcept // after it
	{
		Record* const r = Recording(command);
		if (!r || r->inherits)
			return;
		try
		{
			Leave(*r);
			std::vector<std::pair<VkImage, VkImageLayout>> finished;
			Everything().passes.With(IdOf(r->pass), [&](const Pass& p) {
				for (const Pass::Part& part : p.parts)
					if (part.color < p.attachments.size() && part.color < r->images.size())
						if (const auto after = p.attachments[part.color].after; after != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && after != VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL &&
							after != kGeneral && std::none_of(finished.begin(), finished.end(), [&](const auto& f) { return f.first == r->images[part.color]; }))
							finished.emplace_back(r->images[part.color], after);
			});
			for (const auto& [image, layout] : finished)
				OnFinished(command, *r, image, layout, false);
		}
		catch (...)
		{
		}
	}

	struct BeginPass
	{
		static void On(PFN_vkCmdBeginRenderPass next, VkCommandBuffer command, const VkRenderPassBeginInfo* info, VkSubpassContents contents)
		{
			OnBeginPass(command, info);
			next(command, info, contents);
		}
	};
	struct BeginPass2
	{
		static void On(PFN_vkCmdBeginRenderPass2 next, VkCommandBuffer command, const VkRenderPassBeginInfo* info, const VkSubpassBeginInfo* begin)
		{
			OnBeginPass(command, info);
			next(command, info, begin);
		}
	};
	struct NextPart
	{
		static void On(PFN_vkCmdNextSubpass next, VkCommandBuffer command, VkSubpassContents contents)
		{
			OnNextPart(command);
			next(command, contents);
		}
	};
	struct NextPart2
	{
		static void On(PFN_vkCmdNextSubpass2 next, VkCommandBuffer command, const VkSubpassBeginInfo* begin, const VkSubpassEndInfo* end)
		{
			OnNextPart(command);
			next(command, begin, end);
		}
	};
	struct EndPass
	{
		static void On(PFN_vkCmdEndRenderPass next, VkCommandBuffer command)
		{
			next(command);
			OnEndPass(command);
		}
	};
	struct EndPass2
	{
		static void On(PFN_vkCmdEndRenderPass2 next, VkCommandBuffer command, const VkSubpassEndInfo* end)
		{
			next(command, end);
			OnEndPass(command);
		}
	};
	struct BeginRendering
	{
		static void On(PFN_vkCmdBeginRendering next, VkCommandBuffer command, const VkRenderingInfo* info)
		{
			if (Record* const r = info ? Recording(command) : nullptr)
				try
				{
					r->pass = VK_NULL_HANDLE;
					r->images.clear();
					VkImage picture = VK_NULL_HANDLE;
					VkRenderingAttachmentInfo a{};
					if (info->colorAttachmentCount && info->pColorAttachments)
						a = info->pColorAttachments[0];
					if (a.imageView)
						Everything().views.With(IdOf(a.imageView), [&](VkImage i) { picture = i; });
					const bool goesOn = (info->flags & VK_RENDERING_RESUMING_BIT) != 0u;
					r->inPass = goesOn;
					Enter(command, *r, picture, info->pDepthAttachment && info->pDepthAttachment->imageView, goesOn ? VK_ATTACHMENT_LOAD_OP_LOAD : a.loadOp, a.imageLayout,
						static_cast<uint64_t>(a.loadOp) << 32u ^ info->colorAttachmentCount ^ (info->pDepthAttachment ? 1ull << 40u : 0u));
				}
				catch (...)
				{
					r->inPass = true;
				}
			next(command, info);
		}
	};
	struct EndRendering
	{
		static void On(PFN_vkCmdEndRendering next, VkCommandBuffer command)
		{
			next(command);
			if (Record* const r = Recording(command); r && !r->inherits)
				Leave(*r);
		}
	};

	struct BindPipeline
	{
		static void On(PFN_vkCmdBindPipeline next, VkCommandBuffer command, VkPipelineBindPoint point, VkPipeline pipeline)
		{
			next(command, point, pipeline);
			if (point == VK_PIPELINE_BIND_POINT_GRAPHICS)
				if (Record* const r = Recording(command))
					r->pipeline = pipeline;
		}
	};
	struct SetViews
	{
		static void On(PFN_vkCmdSetViewport next, VkCommandBuffer command, uint32_t first, uint32_t count, const VkViewport* views)
		{
			next(command, first, count, views);
			if (first == 0u && count && views)
				if (Record* const r = Recording(command))
					r->view = views[0];
		}
	};
	struct SetViewsCount
	{
		static void On(PFN_vkCmdSetViewportWithCount next, VkCommandBuffer command, uint32_t count, const VkViewport* views)
		{
			next(command, count, views);
			if (count && views)
				if (Record* const r = Recording(command))
					r->view = views[0];
		}
	};
	struct SetCuts
	{
		static void On(PFN_vkCmdSetScissor next, VkCommandBuffer command, uint32_t first, uint32_t count, const VkRect2D* cuts)
		{
			next(command, first, count, cuts);
			if (first == 0u && count && cuts)
				if (Record* const r = Recording(command))
					r->cut = cuts[0];
		}
	};
	struct SetCutsCount
	{
		static void On(PFN_vkCmdSetScissorWithCount next, VkCommandBuffer command, uint32_t count, const VkRect2D* cuts)
		{
			next(command, count, cuts);
			if (count && cuts)
				if (Record* const r = Recording(command))
					r->cut = cuts[0];
		}
	};
	struct SetDepthTest
	{
		static void On(PFN_vkCmdSetDepthTestEnable next, VkCommandBuffer command, VkBool32 on)
		{
			next(command, on);
			if (Record* const r = Recording(command))
				r->depthTest = on ? 1 : 0;
		}
	};
	struct DrawPlain
	{
		static void On(PFN_vkCmdDraw next, VkCommandBuffer command, uint32_t vertices, uint32_t instances, uint32_t first, uint32_t firstInstance)
		{
			OnDraw(command, vertices, instances, false);
			next(command, vertices, instances, first, firstInstance);
		}
	};
	struct DrawIndexed
	{
		static void On(PFN_vkCmdDrawIndexed next, VkCommandBuffer command, uint32_t indices, uint32_t instances, uint32_t first, int32_t base, uint32_t firstInstance)
		{
			OnDraw(command, indices, instances, false);
			next(command, indices, instances, first, base, firstInstance);
		}
	};
	template <int> struct DrawIndirect // and the one with indices
	{
		static void On(PFN_vkCmdDrawIndirect next, VkCommandBuffer command, VkBuffer buffer, VkDeviceSize at, uint32_t count, uint32_t stride)
		{
			if (count)
				OnDraw(command, 0u, 0u, true);
			next(command, buffer, at, count, stride);
		}
	};
	template <int> struct DrawIndirectCount
	{
		static void On(PFN_vkCmdDrawIndirectCount next, VkCommandBuffer command, VkBuffer buffer, VkDeviceSize at, VkBuffer count, VkDeviceSize countAt, uint32_t most, uint32_t stride)
		{
			if (most)
				OnDraw(command, 0u, 0u, true);
			next(command, buffer, at, count, countAt, most, stride);
		}
	};

	struct Barriers
	{
		static void On(PFN_vkCmdPipelineBarrier next, VkCommandBuffer command, VkPipelineStageFlags from, VkPipelineStageFlags to, VkDependencyFlags flags, uint32_t memories,
			const VkMemoryBarrier* memory, uint32_t buffers, const VkBufferMemoryBarrier* buffer, uint32_t images, const VkImageMemoryBarrier* image)
		{
			if (images && image)
				if (Record* const r = Recording(command))
					try
					{
						for (uint32_t i = 0u; i < images; ++i)
							OnBarrier(command, *r, image[i], image[i].srcAccessMask);
					}
					catch (...)
					{
					}
			next(command, from, to, flags, memories, memory, buffers, buffer, images, image);
		}
	};
	struct Barriers2
	{
		static void On(PFN_vkCmdPipelineBarrier2 next, VkCommandBuffer command, const VkDependencyInfo* info)
		{
			if (info && info->imageMemoryBarrierCount)
				if (Record* const r = Recording(command))
					try
					{
						for (uint32_t i = 0u; i < info->imageMemoryBarrierCount; ++i)
							OnBarrier(command, *r, info->pImageMemoryBarriers[i], info->pImageMemoryBarriers[i].srcAccessMask);
					}
					catch (...)
					{
					}
			next(command, info);
		}
	};

	// Between two images, as the older call and the newer one have it
	template <class Region> void OnCopy(VkCommandBuffer command, VkImage from, VkImage to, uint32_t count, const Region* regions) noexcept
	{
		Record* const r = count && regions ? Recording(command) : nullptr;
		if (!r || r->inPass)
			return;
		try
		{
			const Region& c = regions[0];
			const bool whole = count == 1u && Whole(c.dstOffset, c.extent);
			OnWritten(*r, to, whole && c.srcOffset.x == 0 && c.srcOffset.y == 0 ? from : VK_NULL_HANDLE, whole);
		}
		catch (...)
		{
		}
	}
	template <class Region> void OnBlit(VkCommandBuffer command, VkImage from, VkImage to, uint32_t count, const Region* regions) noexcept
	{
		Record* const r = count && regions ? Recording(command) : nullptr;
		if (!r || r->inPass)
			return;
		try
		{
			const Region& c = regions[0];
			const bool whole = count == 1u && Whole(c.dstOffsets);
			OnWritten(*r, to, whole && Same(c.srcOffsets, c.dstOffsets) ? from : VK_NULL_HANDLE, whole);
		}
		catch (...)
		{
		}
	}
	struct Copy
	{
		static void On(PFN_vkCmdCopyImage next, VkCommandBuffer command, VkImage from, VkImageLayout fromLayout, VkImage to, VkImageLayout toLayout, uint32_t count, const VkImageCopy* regions)
		{
			next(command, from, fromLayout, to, toLayout, count, regions);
			OnCopy(command, from, to, count, regions);
		}
	};
	struct Copy2
	{
		static void On(PFN_vkCmdCopyImage2 next, VkCommandBuffer command, const VkCopyImageInfo2* info)
		{
			next(command, info);
			if (info)
				OnCopy(command, info->srcImage, info->dstImage, info->regionCount, info->pRegions);
		}
	};
	struct Resolve
	{
		static void On(PFN_vkCmdResolveImage next, VkCommandBuffer command, VkImage from, VkImageLayout fromLayout, VkImage to, VkImageLayout toLayout, uint32_t count,
			const VkImageResolve* regions)
		{
			next(command, from, fromLayout, to, toLayout, count, regions);
			OnCopy(command, from, to, count, regions);
		}
	};
	struct Resolve2
	{
		static void On(PFN_vkCmdResolveImage2 next, VkCommandBuffer command, const VkResolveImageInfo2* info)
		{
			next(command, info);
			if (info)
				OnCopy(command, info->srcImage, info->dstImage, info->regionCount, info->pRegions);
		}
	};
	struct Blit
	{
		static void On(PFN_vkCmdBlitImage next, VkCommandBuffer command, VkImage from, VkImageLayout fromLayout, VkImage to, VkImageLayout toLayout, uint32_t count,
			const VkImageBlit* regions, VkFilter filter)
		{
			next(command, from, fromLayout, to, toLayout, count, regions, filter);
			OnBlit(command, from, to, count, regions);
		}
	};
	struct Blit2
	{
		static void On(PFN_vkCmdBlitImage2 next, VkCommandBuffer command, const VkBlitImageInfo2* info)
		{
			next(command, info);
			if (info)
				OnBlit(command, info->srcImage, info->dstImage, info->regionCount, info->pRegions);
		}
	};
	struct Upload
	{
		static void On(PFN_vkCmdCopyBufferToImage next, VkCommandBuffer command, VkBuffer from, VkImage to, VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions)
		{
			next(command, from, to, layout, count, regions);
			if (Record* const r = count && regions ? Recording(command) : nullptr)
				try
				{
					OnWritten(*r, to, VK_NULL_HANDLE, count == 1u && Whole(regions[0].imageOffset, regions[0].imageExtent));
				}
				catch (...)
				{
				}
		}
	};
	struct Clear
	{
		static void On(PFN_vkCmdClearColorImage next, VkCommandBuffer command, VkImage image, VkImageLayout layout, const VkClearColorValue* color, uint32_t count,
			const VkImageSubresourceRange* ranges)
		{
			next(command, image, layout, color, count, ranges);
			if (Record* const r = Recording(command))
				try
				{
					OnWritten(*r, image, VK_NULL_HANDLE, true);
				}
				catch (...)
				{
				}
		}
	};
	struct Execute
	{
		static void On(PFN_vkCmdExecuteCommands next, VkCommandBuffer command, uint32_t count, const VkCommandBuffer* others)
		{
			next(command, count, others);
			Record* const r = Recording(command);
			if (!r)
				return;
			try
			{
				for (uint32_t i = 0u; i < count; ++i)
				{
					const Record* const other = Everything().records.Of(others[i], false);
					if (!other)
						continue;
					if (other->inherits)
						r->saw |= other->saw;
					for (const Note& n : other->notes)
					{
						const Id picture = n.picture == kInherited ? IdOf(r->target) : n.picture;
						if (!picture)
							continue;
						r->Add(n.what, picture, n.copy, n.from);
						if (Record::Touched* const t = r->Of((VkImage)picture); t && n.what != What::Kept && n.what != What::Finished)
							if (n.what != What::Wash || OverBits() == 3u)
								t->over = n.what == What::Interface || n.what == What::Wash;
					}
				}
			}
			catch (...)
			{
			}
		}
	};

	void OnSubmit(VkCommandBuffer command)
	{
		All& all = Everything();
		if (const Record* const r = all.records.Of(command, false))
			for (const Note& n : r->notes)
				// One that is handed in twice may have copies that went to others since
				if (!n.copy || all.copies.Has(n.copy))
					all.order.Put(n);
	}
	struct Submit
	{
		static VkResult On(PFN_vkQueueSubmit next, VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence)
		{
			if (!tOwn && Active() && submits)
				try
				{
					std::unique_lock guard(Everything().lock);
					for (uint32_t i = 0u; i < count; ++i)
						for (uint32_t k = 0u; k < submits[i].commandBufferCount; ++k)
							OnSubmit(submits[i].pCommandBuffers[k]);
				}
				catch (...)
				{
				}
			return next(queue, count, submits, fence);
		}
	};
	struct Submit2
	{
		static VkResult On(PFN_vkQueueSubmit2 next, VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
		{
			if (!tOwn && Active() && submits)
				try
				{
					std::unique_lock guard(Everything().lock);
					for (uint32_t i = 0u; i < count; ++i)
						for (uint32_t k = 0u; k < submits[i].commandBufferInfoCount; ++k)
							OnSubmit(submits[i].pCommandBufferInfos[k].commandBuffer);
				}
				catch (...)
				{
				}
			return next(queue, count, submits, fence);
		}
	};

	// What the game makes. Noted from the start, whether anything is looked for or not
	struct MakeImage
	{
		static VkResult On(PFN_vkCreateImage next, VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image)
		{
			const VkResult result = next(device, info, allocator, image);
			if (!tOwn && result == VK_SUCCESS && info && image)
				try
				{
					Facts f;
					if (info->imageType == VK_IMAGE_TYPE_2D && info->samples == VK_SAMPLE_COUNT_1_BIT && info->mipLevels == 1u && info->arrayLayers == 1u &&
						!(info->flags & VK_IMAGE_CREATE_PROTECTED_BIT) && PictureFormatVk(info->format) != VK_FORMAT_UNDEFINED)
						f = { info->extent.width, info->extent.height, PictureFormatVk(info->format), (info->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u };
					Everything().images.Put(IdOf(*image), f);
				}
				catch (...)
				{
				}
			return result;
		}
	};
	struct EndImage
	{
		static void On(PFN_vkDestroyImage next, VkDevice device, VkImage image, const VkAllocationCallbacks* allocator)
		{
			if (!tOwn && image)
				Everything().images.Forget(IdOf(image));
			next(device, image, allocator);
		}
	};
	struct MakeView
	{
		static VkResult On(PFN_vkCreateImageView next, VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* view)
		{
			const VkResult result = next(device, info, allocator, view);
			if (!tOwn && result == VK_SUCCESS && info && view)
				try
				{
					// One that was there before in its place is over
					if (PictureFormatVk(info->format) != VK_FORMAT_UNDEFINED && info->subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
						info->subresourceRange.baseMipLevel == 0u && info->subresourceRange.baseArrayLayer == 0u)
						Everything().views.Put(IdOf(*view), info->image);
					else
						Everything().views.Forget(IdOf(*view));
				}
				catch (...)
				{
				}
			return result;
		}
	};
	struct EndView
	{
		static void On(PFN_vkDestroyImageView next, VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator)
		{
			if (!tOwn && view)
				Everything().views.Forget(IdOf(view));
			next(device, view, allocator);
		}
	};
	struct MakeFrame
	{
		static VkResult On(PFN_vkCreateFramebuffer next, VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* frame)
		{
			const VkResult result = next(device, info, allocator, frame);
			if (!tOwn && result == VK_SUCCESS && info && frame)
				try
				{
					Frame f;
					if (!(info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && info->pAttachments)
						f.views.assign(info->pAttachments, info->pAttachments + info->attachmentCount);
					Everything().frames.Put(IdOf(*frame), std::move(f));
				}
				catch (...)
				{
				}
			return result;
		}
	};
	template <class Info> void OnPass(const Info& info, VkRenderPass made) noexcept
	{
		try
		{
			Pass p;
			for (uint32_t i = 0u; i < info.attachmentCount; ++i)
				p.attachments.push_back({ info.pAttachments[i].loadOp, info.pAttachments[i].initialLayout, info.pAttachments[i].finalLayout });
			for (uint32_t i = 0u; i < info.subpassCount; ++i)
			{
				const auto& s = info.pSubpasses[i];
				p.parts.push_back({ s.colorAttachmentCount ? s.pColorAttachments[0].attachment : VK_ATTACHMENT_UNUSED,
					s.pDepthStencilAttachment && s.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED });
			}
			Everything().passes.Put(IdOf(made), std::move(p));
		}
		catch (...)
		{
		}
	}
	struct MakePass
	{
		static VkResult On(PFN_vkCreateRenderPass next, VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass)
		{
			const VkResult result = next(device, info, allocator, pass);
			if (!tOwn && result == VK_SUCCESS && info && pass)
				OnPass(*info, *pass);
			return result;
		}
	};
	struct MakePass2
	{
		static VkResult On(PFN_vkCreateRenderPass2 next, VkDevice device, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass)
		{
			const VkResult result = next(device, info, allocator, pass);
			if (!tOwn && result == VK_SUCCESS && info && pass)
				OnPass(*info, *pass);
			return result;
		}
	};

	PipelineFacts FactsOf(const VkGraphicsPipelineCreateInfo& info) noexcept
	{
		PipelineFacts f;
		// One that is put together from others has no states of its own
		if (!info.pRasterizationState || !info.pMultisampleState)
			return f;
		f.is.known = true;
		if (info.pDynamicState)
			for (uint32_t i = 0u; i < info.pDynamicState->dynamicStateCount; ++i)
				switch (info.pDynamicState->pDynamicStates[i])
				{
				case VK_DYNAMIC_STATE_VIEWPORT:
				case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT: f.viewLater = true; break;
				case VK_DYNAMIC_STATE_SCISSOR:
				case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT: f.cutLater = true; break;
				case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE: f.depthLater = true; break;
				default: break;
				}
		if (info.pRasterizationState->rasterizerDiscardEnable)
			return f;
		if (const auto* const v = info.pViewportState)
		{
			if (!f.viewLater && v->viewportCount && v->pViewports)
				f.view = v->pViewports[0];
			if (!f.cutLater && v->scissorCount && v->pScissors)
				f.cut = v->pScissors[0];
		}
		if (const auto* const d = info.pDepthStencilState)
			f.is.depth = d->depthTestEnable && !(d->depthCompareOp == VK_COMPARE_OP_ALWAYS && !d->depthWriteEnable);
		if (const auto* const b = info.pColorBlendState)
			f.is.blends = b->logicOpEnable || (b->attachmentCount && b->pAttachments && b->pAttachments[0].blendEnable);
		return f;
	}
	struct MakePipelines
	{
		static VkResult On(PFN_vkCreateGraphicsPipelines next, VkDevice device, VkPipelineCache cache, uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
			const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
		{
			const VkResult result = next(device, cache, count, infos, allocator, pipelines);
			if (!tOwn && result >= VK_SUCCESS && infos && pipelines)
				try
				{
					for (uint32_t i = 0u; i < count; ++i)
						if (pipelines[i])
							Everything().pipelines.Put(IdOf(pipelines[i]), FactsOf(infos[i]));
				}
				catch (...)
				{
				}
			return result;
		}
	};

	// must: without it nothing can be found
	struct Entry
	{
		const char* names[2];
		void* hooks[2];
		void** was[2];
		bool must;
	};
	template <class T, class F> Entry EntryOf(const char* name, const char* older, bool must)
	{
		using H = Hook<T, F>;
		return { { name, older }, { reinterpret_cast<void*>(&H::template Call<0>), reinterpret_cast<void*>(&H::template Call<1>) },
			{ reinterpret_cast<void**>(&H::was[0]), reinterpret_cast<void**>(&H::was[1]) }, must };
	}

	bool HookAll(const find_hudless::vk::Device& d, bool (*mayHook)(void*))
	{
		// What is made first, and who hands it in last: until then nothing is done with the rest
		const Entry entries[] = {
			EntryOf<MakeImage, PFN_vkCreateImage>("vkCreateImage", nullptr, true), EntryOf<EndImage, PFN_vkDestroyImage>("vkDestroyImage", nullptr, true),
			EntryOf<MakeView, PFN_vkCreateImageView>("vkCreateImageView", nullptr, true), EntryOf<EndView, PFN_vkDestroyImageView>("vkDestroyImageView", nullptr, true),
			EntryOf<MakeFrame, PFN_vkCreateFramebuffer>("vkCreateFramebuffer", nullptr, true), EntryOf<MakePass, PFN_vkCreateRenderPass>("vkCreateRenderPass", nullptr, true),
			EntryOf<MakePass2, PFN_vkCreateRenderPass2>("vkCreateRenderPass2", "vkCreateRenderPass2KHR", false),
			EntryOf<MakePipelines, PFN_vkCreateGraphicsPipelines>("vkCreateGraphicsPipelines", nullptr, true),
			EntryOf<Begin, PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer", nullptr, true),
			EntryOf<BeginPass, PFN_vkCmdBeginRenderPass>("vkCmdBeginRenderPass", nullptr, true),
			EntryOf<BeginPass2, PFN_vkCmdBeginRenderPass2>("vkCmdBeginRenderPass2", "vkCmdBeginRenderPass2KHR", false),
			EntryOf<NextPart, PFN_vkCmdNextSubpass>("vkCmdNextSubpass", nullptr, true),
			EntryOf<NextPart2, PFN_vkCmdNextSubpass2>("vkCmdNextSubpass2", "vkCmdNextSubpass2KHR", false),
			EntryOf<EndPass, PFN_vkCmdEndRenderPass>("vkCmdEndRenderPass", nullptr, true),
			EntryOf<EndPass2, PFN_vkCmdEndRenderPass2>("vkCmdEndRenderPass2", "vkCmdEndRenderPass2KHR", false),
			EntryOf<BeginRendering, PFN_vkCmdBeginRendering>("vkCmdBeginRendering", "vkCmdBeginRenderingKHR", false),
			EntryOf<EndRendering, PFN_vkCmdEndRendering>("vkCmdEndRendering", "vkCmdEndRenderingKHR", false),
			EntryOf<BindPipeline, PFN_vkCmdBindPipeline>("vkCmdBindPipeline", nullptr, true),
			EntryOf<SetViews, PFN_vkCmdSetViewport>("vkCmdSetViewport", nullptr, true),
			EntryOf<SetViewsCount, PFN_vkCmdSetViewportWithCount>("vkCmdSetViewportWithCount", "vkCmdSetViewportWithCountEXT", false),
			EntryOf<SetCuts, PFN_vkCmdSetScissor>("vkCmdSetScissor", nullptr, true),
			EntryOf<SetCutsCount, PFN_vkCmdSetScissorWithCount>("vkCmdSetScissorWithCount", "vkCmdSetScissorWithCountEXT", false),
			EntryOf<SetDepthTest, PFN_vkCmdSetDepthTestEnable>("vkCmdSetDepthTestEnable", "vkCmdSetDepthTestEnableEXT", false),
			EntryOf<DrawPlain, PFN_vkCmdDraw>("vkCmdDraw", nullptr, true), EntryOf<DrawIndexed, PFN_vkCmdDrawIndexed>("vkCmdDrawIndexed", nullptr, true),
			EntryOf<DrawIndirect<0>, PFN_vkCmdDrawIndirect>("vkCmdDrawIndirect", nullptr, false),
			EntryOf<DrawIndirect<1>, PFN_vkCmdDrawIndexedIndirect>("vkCmdDrawIndexedIndirect", nullptr, false),
			EntryOf<DrawIndirectCount<0>, PFN_vkCmdDrawIndirectCount>("vkCmdDrawIndirectCount", "vkCmdDrawIndirectCountKHR", false),
			EntryOf<DrawIndirectCount<1>, PFN_vkCmdDrawIndexedIndirectCount>("vkCmdDrawIndexedIndirectCount", "vkCmdDrawIndexedIndirectCountKHR", false),
			EntryOf<Barriers, PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier", nullptr, true),
			EntryOf<Barriers2, PFN_vkCmdPipelineBarrier2>("vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR", false),
			EntryOf<Copy, PFN_vkCmdCopyImage>("vkCmdCopyImage", nullptr, true), EntryOf<Copy2, PFN_vkCmdCopyImage2>("vkCmdCopyImage2", "vkCmdCopyImage2KHR", false),
			EntryOf<Blit, PFN_vkCmdBlitImage>("vkCmdBlitImage", nullptr, true), EntryOf<Blit2, PFN_vkCmdBlitImage2>("vkCmdBlitImage2", "vkCmdBlitImage2KHR", false),
			EntryOf<Resolve, PFN_vkCmdResolveImage>("vkCmdResolveImage", nullptr, false),
			EntryOf<Resolve2, PFN_vkCmdResolveImage2>("vkCmdResolveImage2", "vkCmdResolveImage2KHR", false),
			EntryOf<Upload, PFN_vkCmdCopyBufferToImage>("vkCmdCopyBufferToImage", nullptr, false),
			EntryOf<Clear, PFN_vkCmdClearColorImage>("vkCmdClearColorImage", nullptr, false),
			EntryOf<Execute, PFN_vkCmdExecuteCommands>("vkCmdExecuteCommands", nullptr, true),
			EntryOf<Submit, PFN_vkQueueSubmit>("vkQueueSubmit", nullptr, true), EntryOf<Submit2, PFN_vkQueueSubmit2>("vkQueueSubmit2", "vkQueueSubmit2KHR", false) };

		std::vector<void*> made;
		const char* missing = nullptr;
		for (const Entry& e : entries)
		{
			bool any = false;
			for (uint32_t i = 0u; i < 2u && !missing; ++i)
			{
				void* const code = e.names[i] ? reinterpret_cast<void*>(d.function(d.device, e.names[i])) : nullptr;
				if (!code || !mayHook(code))
					continue;
				const MH_STATUS status = MH_CreateHook(code, e.hooks[i], e.was[i]);
				if (status == MH_OK)
				{
					made.push_back(code);
					any = true;
				}
				// Both names are often one function. One that is hooked for something else isn't this one's
				else if (status == MH_ERROR_ALREADY_CREATED && i == 1u && any)
					continue;
			}
			if (e.must && !any && !missing)
				missing = e.names[0];
		}
		if (!missing)
			for (void* const code : made)
				if (MH_QueueEnableHook(code) != MH_OK)
					missing = "a hook";
		if (!missing && MH_ApplyQueued() != MH_OK)
			missing = "the hooks";
		if (!missing)
			return true;
		for (void* const code : made)
		{
			MH_DisableHook(code);
			MH_RemoveHook(code);
		}
		Log::Warn("The picture without HUD can't be looked for in this Vulkan game: {} can't be followed", missing);
		return false;
	}
} // namespace

namespace find_hudless::vk
{
	void Start(const Device& d, bool (*mayHook)(void*)) noexcept
	{
		static std::mutex once;
		if (!Wanted() || !d.device || !d.function || !d.instanceFunction || !mayHook)
			return;
		try
		{
			std::scoped_lock guard(once);
			All& all = Everything();
			if (all.gpu.device)
				return;
			Gpu gpu;
			gpu.device = d.device;
			if (const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(d.instanceFunction(d.instance, "vkGetPhysicalDeviceMemoryProperties")))
				memory(d.physical, &gpu.memory);
			bool all_ = gpu.memory.memoryTypeCount != 0u;
#define X(name) all_ = (gpu.f.name = reinterpret_cast<PFN_##name>(d.function(d.device, #name))) != nullptr && all_;
			FIND_HUDLESS_VK_FNS(X)
#undef X
			all.gpu = gpu;
			if (!all_ || !HookAll(d, mayHook))
				return;
			gHooked.store(true, std::memory_order_release);
			Log::Info("The picture without HUD is looked for in what the game draws with Vulkan, where the game gives none");
		}
		catch (...)
		{
		}
	}

	void Skip(VkCommandBuffer command) noexcept
	{
		if (!command || !Active())
			return;
		if (Record* const r = Everything().records.Of(command, false))
			r->own = true;
	}

	void NotNeeded(bool given) noexcept
	{
		if (!gSize.exchange(0u, std::memory_order_relaxed) && !given)
			return;
		gSource.store(kNoSource, std::memory_order_relaxed);
		Say(given ? State::Given : State::Waiting);
	}

	bool Find(VkDevice device, VkCommandBuffer command, VkImage shown, VkFormat format, uint32_t width, uint32_t height, Picture& found) noexcept
	{
		found = {};
		if (!Wanted() || !device || !shown)
		{
			NotNeeded(false);
			return false;
		}
		try
		{
			All& all = Everything();
			if (!gHooked.load(std::memory_order_acquire))
			{
				Say(all.gpu.device ? State::NotHere : State::NextStart);
				return false;
			}
			std::unique_lock guard(all.lock);
			const VkFormat kind = PictureFormatVk(format);
			if (all.gpu.device != device || all.comparison.Failed() || kind == VK_FORMAT_UNDEFINED || width > 65535u || height > 65535u)
			{
				gSize.store(0u, std::memory_order_relaxed);
				Say(State::NotHere);
				return false;
			}
			if (all.width != width || all.height != height || all.format != format)
			{
				all.width = width;
				all.height = height;
				all.format = format;
				all.order.Clear();
				all.trial.Clear();
				all.copies.Size(width, height, format);
			}

			const bool sure = all.trial.Sure();
			all.comparison.Collect([&](const Counts& c, uint64_t frame, uint32_t source) { all.trial.Compared(c, frame, source); });
			if (all.trial.Sure() != sure && all.toldTimes++ < 12u)
				Tell(!sure, all.trial.Source());

			const uint32_t source = all.trial.Source();
			const Image picture = all.trial.Rests() ? Image{} : all.copies.Use(all.order.Copy(IdOf(shown), source));
			all.order.Shown(IdOf(shown));
			all.copies.Shown(all.gpu);
			all.trial.Shown(picture.image != VK_NULL_HANDLE);

			gSize.store(Packed(width, height, kind), std::memory_order_relaxed);
			gSource.store(all.trial.Rests() ? kNoSource : all.trial.Source(), std::memory_order_relaxed);
			gUntil.store(GetTickCount64() + find_hudless::kFollowsMs, std::memory_order_relaxed);
			const bool good = all.trial.Sure() && !all.trial.Doubts();
			Say(good ? State::Found : all.trial.Sure() ? State::Covered : all.trial.Rounds() ? State::NotFound : State::Looking, all.trial.Source());

			Skip(command);
			if (!picture.image)
				all.comparison.Skipped();
			else if (!all.comparison.Record(all.gpu, command, picture.image, shown, width, height, source))
				Log::Warn("The picture without HUD can't be looked for: what compares it couldn't be created");
			if (!good || !picture.image)
				return false;
			found = { picture.image, picture.view };
			return true;
		}
		catch (...)
		{
			return false;
		}
	}
} // namespace find_hudless::vk
