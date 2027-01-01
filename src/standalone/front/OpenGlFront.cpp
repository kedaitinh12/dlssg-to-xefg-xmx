// SPDX-License-Identifier: GPL-3.0-or-later
//
// OpenGL: the picture is the back buffer where the game calls SwapBuffers. It is drawn into a texture that the front's own Direct3D 11 device
// (Bridge11.h) shares with OpenGL (WGL_NV_DX_interop2, which the drivers for NVIDIA, AMD and Intel have) and stays on the GPU. Without that
// it goes through system memory. The first row is the lowest one, the host turns the picture over.
//
// With FindInterface the picture as it was before the game drew its interface over it goes along (BeforeInterface). What the game draws with is told by hooks for
// that, which are there only then.
//
// opengl32.dll isn't linked: most games don't use it.

#include "Bridge11.h"
#include "Hooks.h"
#include "../InterfacePolicy.h"

#include <GL/gl.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>
#include <mutex>
#include <type_traits>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
// Windows' gl.h ends at OpenGL 1.1
constexpr GLenum kReadFramebuffer = 0x8CA8, kDrawFramebuffer = 0x8CA9, kDrawFramebufferBinding = 0x8CA6, kReadFramebufferBinding = 0x8CAA,
	kColorAttachment0 = 0x8CE0, kFramebufferComplete = 0x8CD5, kFramebufferSrgb = 0x8DB9, kPixelPackBuffer = 0x88EB, kPixelPackBufferBinding = 0x88ED,
	kStreamRead = 0x88E1, kReadOnly = 0x88B8, kSyncGpuCommandsComplete = 0x9117, kAlreadySignaled = 0x911A, kConditionSatisfied = 0x911C, kDeviceLuid = 0x9599;
constexpr GLenum kFramebuffer = 0x8D40, kPixelUnpackBuffer = 0x88EC, kPixelUnpackBufferBinding = 0x88EF;
constexpr GLint kRgba8 = 0x8058;
constexpr GLbitfield kSyncFlush = 1u;
constexpr GLenum kWriteDiscard = 0x0002; // WGL_ACCESS_WRITE_DISCARD_NV
using GLsync = struct Sync*;

struct Functions
{
	// opengl32.dll's
	decltype(&glGetIntegerv) getIntegerv = nullptr;
	decltype(&glIsEnabled) isEnabled = nullptr;
	decltype(&glEnable) enable = nullptr;
	decltype(&glDisable) disable = nullptr;
	decltype(&glGetError) getError = nullptr;
	decltype(&glFlush) flush = nullptr;
	decltype(&glReadBuffer) readBuffer = nullptr;
	decltype(&glReadPixels) readPixels = nullptr;
	decltype(&glPixelStorei) pixelStorei = nullptr;
	decltype(&glGenTextures) genTextures = nullptr;
	decltype(&glDeleteTextures) deleteTextures = nullptr;
	decltype(&glBindTexture) bindTexture = nullptr;
	decltype(&glTexImage2D) texImage2D = nullptr;

	// The driver's, for one context
	void(APIENTRY* genFramebuffers)(GLsizei, GLuint*) = nullptr;
	void(APIENTRY* deleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
	void(APIENTRY* bindFramebuffer)(GLenum, GLuint) = nullptr;
	void(APIENTRY* framebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
	GLenum(APIENTRY* checkFramebufferStatus)(GLenum) = nullptr;
	void(APIENTRY* blitFramebuffer)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum) = nullptr;
	void(APIENTRY* genBuffers)(GLsizei, GLuint*) = nullptr;
	void(APIENTRY* deleteBuffers)(GLsizei, const GLuint*) = nullptr;
	void(APIENTRY* bindBuffer)(GLenum, GLuint) = nullptr;
	void(APIENTRY* bufferData)(GLenum, ptrdiff_t, const void*, GLenum) = nullptr;
	void*(APIENTRY* mapBuffer)(GLenum, GLenum) = nullptr;
	GLboolean(APIENTRY* unmapBuffer)(GLenum) = nullptr;
	GLsync(APIENTRY* fenceSync)(GLenum, GLbitfield) = nullptr;
	GLenum(APIENTRY* clientWaitSync)(GLsync, GLbitfield, uint64_t) = nullptr;
	void(APIENTRY* deleteSync)(GLsync) = nullptr;
	void(APIENTRY* getUnsignedBytev)(GLenum, GLubyte*) = nullptr;
	HANDLE(WINAPI* dxOpenDevice)(void*) = nullptr;
	BOOL(WINAPI* dxCloseDevice)(HANDLE) = nullptr;
	HANDLE(WINAPI* dxRegisterObject)(HANDLE, void*, GLuint, GLenum, GLenum) = nullptr;
	BOOL(WINAPI* dxUnregisterObject)(HANDLE, HANDLE) = nullptr;
	BOOL(WINAPI* dxLockObjects)(HANDLE, GLint, HANDLE*) = nullptr;
	BOOL(WINAPI* dxUnlockObjects)(HANDLE, GLint, HANDLE*) = nullptr;
};

using SwapFn = BOOL(WINAPI*)(HDC);
using SwapLayersFn = BOOL(WINAPI*)(HDC, UINT);
SwapFn gSwapBuffers = nullptr, gWglSwapBuffers = nullptr;
SwapLayersFn gWglSwapLayerBuffers = nullptr;
HGLRC(WINAPI* gCurrentContext)() = nullptr;
HDC(WINAPI* gCurrentDc)() = nullptr;
PROC(WINAPI* gGetProcAddress)(LPCSTR) = nullptr;
Functions gl{};

template <class Fn>
bool Driver(Fn& function, const char* name, const char* other = nullptr) noexcept
{
	const PROC p = gGetProcAddress(name);
	const auto value = reinterpret_cast<intptr_t>(p);
	function = value >= -1 && value <= 3 ? nullptr : reinterpret_cast<Fn>(p); // some drivers say no with a small number
	return function || (other && Driver(function, other));
}

// What was bound, to be bound again
struct Bound
{
	explicit Bound(GLenum binding) noexcept
	{
		GLint n = 0;
		gl.getIntegerv(binding, &n);
		name = static_cast<GLuint>(n);
	}
	GLuint name = 0u;
};
// Off for a moment
struct Without
{
	explicit Without(GLenum c) noexcept : cap(c), was(gl.isEnabled(c) != GL_FALSE)
	{
		if (was)
			gl.disable(cap);
	}
	~Without()
	{
		if (was)
			gl.enable(cap);
	}
	Without(const Without&) = delete;
	Without& operator=(const Without&) = delete;
	GLenum cap;
	bool was;
};
// Both framebuffers, for what is between it and its end
struct Framebuffers
{
	Framebuffers() noexcept : draw(kDrawFramebufferBinding), read(kReadFramebufferBinding) {}
	~Framebuffers()
	{
		gl.bindFramebuffer(kReadFramebuffer, read.name);
		gl.bindFramebuffer(kDrawFramebuffer, draw.name);
	}
	Framebuffers(const Framebuffers&) = delete;
	Framebuffers& operator=(const Framebuffers&) = delete;
	const Bound draw, read;
};

// The picture as it was before the game drew its interface over it, as front/D3d9Front.cpp has it: InterfacePolicy.h says before which draw that is, and learns it
// from small copies of both pictures, which come back a few pictures later. All of it is in the game's context, on the thread that shows the pictures
class BeforeInterface
{
public:
	bool Open(GLsizei w, GLsizei h) noexcept
	{
		rule = {};
		said = Said::Nothing;
		width = w;
		height = h;
		if (!gl.genFramebuffers || !gl.deleteFramebuffers || !gl.bindFramebuffer || !gl.framebufferTexture2D || !gl.checkFramebufferStatus || !gl.blitFramebuffer || !gl.genBuffers ||
			!gl.deleteBuffers || !gl.bindBuffer || !gl.bufferData || !gl.mapBuffer || !gl.unmapBuffer || !gl.fenceSync || !gl.clientWaitSync || !gl.deleteSync)
		{
			FrontLog("OpenGL: this driver can't keep the picture from before the interface");
			return false;
		}
		const Framebuffers bound;
		const Bound pack(kPixelPackBufferBinding), texture(GL_TEXTURE_BINDING_2D), unpack(kPixelUnpackBufferBinding);
		gl.bindBuffer(kPixelUnpackBuffer, 0u);
		gl.genTextures(kTextures, textures);
		gl.genFramebuffers(kTextures, framebuffers);
		bool ok = true;
		for (int i = 0; i < kTextures; ++i)
		{
			gl.bindTexture(GL_TEXTURE_2D, textures[i]);
			gl.texImage2D(GL_TEXTURE_2D, 0, kRgba8, i == kLittle ? kAcross : w, i == kLittle ? 2 * kDown : h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
			gl.bindFramebuffer(kDrawFramebuffer, framebuffers[i]);
			gl.framebufferTexture2D(kDrawFramebuffer, kColorAttachment0, GL_TEXTURE_2D, textures[i], 0);
			ok = ok && gl.checkFramebufferStatus(kDrawFramebuffer) == kFramebufferComplete;
		}
		for (Look& l : looks)
		{
			gl.genBuffers(1, &l.buffer);
			gl.bindBuffer(kPixelPackBuffer, l.buffer);
			gl.bufferData(kPixelPackBuffer, static_cast<ptrdiff_t>(kAcross) * 2 * kDown * 4, nullptr, kStreamRead);
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
		gl.bindBuffer(kPixelUnpackBuffer, unpack.name);
		gl.bindTexture(GL_TEXTURE_2D, texture.name);
		known = false;
		if (ok)
			thread.store(GetCurrentThreadId(), std::memory_order_release);
		else
			FrontLog("OpenGL: no textures for the picture from before the interface");
		return ok;
	}
	// With the context that it was made in
	void Drop() noexcept
	{
		for (Look& l : looks)
		{
			if (l.fence)
				gl.deleteSync(l.fence);
			if (l.buffer)
				gl.deleteBuffers(1, &l.buffer);
		}
		if (framebuffers[0])
			gl.deleteFramebuffers(kTextures, framebuffers);
		if (textures[0])
			gl.deleteTextures(kTextures, textures);
		Forget();
	}
	void Forget() noexcept // the context is gone, or another one
	{
		thread.store(0u, std::memory_order_release);
		std::fill(std::begin(framebuffers), std::end(framebuffers), 0u);
		std::fill(std::begin(textures), std::end(textures), 0u);
		for (Look& l : looks)
			l = {};
	}
	GLuint Kept() const noexcept { return framebuffers[kKept]; }

	// What the game says to OpenGL, on any thread
	bool Watches() const noexcept { return thread.load(std::memory_order_acquire) == GetCurrentThreadId() && !Inside::Now(); }
	void Unknown() noexcept { known = false; }
	void Switch(GLenum cap, bool on) noexcept
	{
		if (cap == GL_BLEND)
			blend = on;
		else if (cap == GL_DEPTH_TEST)
			depth = on;
	}
	void DepthBy(GLenum function) noexcept { always = function == GL_ALWAYS; }
	void Target(GLenum target, GLuint name) noexcept
	{
		if (target == kFramebuffer || target == kDrawFramebuffer)
			drawn = name;
	}
	// Before a draw. copies: it writes a picture over another one, whatever the state is
	void Draw(bool copies = false) noexcept
	{
		if (!known)
		{
			blend = gl.isEnabled(GL_BLEND) != GL_FALSE;
			depth = gl.isEnabled(GL_DEPTH_TEST) != GL_FALSE;
			always = Bound(GL_DEPTH_FUNC).name == GL_ALWAYS;
			drawn = Bound(kDrawFramebufferBinding).name;
			known = true;
		}
		if (drawn != 0u || !rule.Draw(!copies && blend && (!depth || always)))
			return;
		const Framebuffers bound;
		Take(framebuffers[kKept]);
	}

	// At the end of a picture: whether Kept() has what it was before its interface
	bool Shown() noexcept
	{
		known = false; // once for each picture, whatever this has missed
		const bool had = rule.Shown();
		const Bound pack(kPixelPackBufferBinding);
		for (Look& l : looks)
			if (l.fence)
				if (const GLenum state = gl.clientWaitSync(l.fence, kSyncFlush, 0u); state == kAlreadySignaled || state == kConditionSatisfied)
				{
					gl.deleteSync(l.fence);
					l.fence = nullptr;
					gl.bindBuffer(kPixelPackBuffer, l.buffer);
					if (const auto* const data = static_cast<const uint8_t*>(gl.mapBuffer(kPixelPackBuffer, kReadOnly)))
					{
						Compare(data);
						gl.unmapBuffer(kPixelPackBuffer);
					}
				}
		if (Look& next = looks[turn % std::size(looks)]; had && !next.fence)
		{
			++turn;
			const Framebuffers bound;
			Take(framebuffers[kWhole]); // one of several samples can't be made smaller at once
			{
				const Without scissor(GL_SCISSOR_TEST), srgb(kFramebufferSrgb);
				gl.bindFramebuffer(kDrawFramebuffer, framebuffers[kLittle]);
				for (int i = 0; i < 2; ++i)
				{
					gl.bindFramebuffer(kReadFramebuffer, framebuffers[i == 0 ? kKept : kWhole]);
					gl.blitFramebuffer(0, 0, width, height, 0, i * kDown, kAcross, (i + 1) * kDown, GL_COLOR_BUFFER_BIT, GL_LINEAR);
				}
			}
			gl.bindFramebuffer(kReadFramebuffer, framebuffers[kLittle]);
			gl.bindBuffer(kPixelPackBuffer, next.buffer);
			const Packed rows;
			gl.readPixels(0, 0, kAcross, 2 * kDown, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
			next.fence = gl.fenceSync(kSyncGpuCommandsComplete, 0u);
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
		const bool sure = rule.Sure();
		if (const Said now = rule.GaveUp() ? Said::Never : sure ? Said::Found : said; now != said)
		{
			said = now;
			if (now == Said::Found)
				FrontLog("OpenGL: the picture without the interface is found, before draw %u over the scene", rule.Skipped() + 1u);
			else
				FrontLog("OpenGL: the interface isn't told apart from the scene");
		}
		return had && sure;
	}

	// How rows of pixels are laid out in memory, as the game had it afterwards
	struct Packed
	{
		Packed() noexcept
		{
			for (size_t i = 0; i < std::size(kPack); ++i)
			{
				gl.getIntegerv(kPack[i], &before[i]);
				gl.pixelStorei(kPack[i], kMine[i]);
			}
		}
		~Packed()
		{
			for (size_t i = 0; i < std::size(kPack); ++i)
				gl.pixelStorei(kPack[i], before[i]);
		}
		Packed(const Packed&) = delete;
		Packed& operator=(const Packed&) = delete;
		static constexpr GLenum kPack[] = { GL_PACK_ALIGNMENT, GL_PACK_ROW_LENGTH, GL_PACK_SKIP_ROWS, GL_PACK_SKIP_PIXELS };
		static constexpr GLint kMine[] = { 4, 0, 0, 0 };
		GLint before[std::size(kPack)]{};
	};

private:
	enum : int { kKept, kWhole, kLittle, kTextures };
	enum class Said : uint32_t { Nothing, Found, Never };
	static constexpr GLsizei kAcross = static_cast<GLsizei>(InterfaceRule::kAcross), kDown = static_cast<GLsizei>(InterfaceRule::kDown);
	struct Look
	{
		GLuint buffer = 0u;
		GLsync fence = nullptr;
	};

	// The back buffer as it is now. The caller has the framebuffers bound again
	void Take(GLuint into) noexcept
	{
		const Without scissor(GL_SCISSOR_TEST), srgb(kFramebufferSrgb);
		gl.bindFramebuffer(kReadFramebuffer, 0u);
		const Bound buffer(GL_READ_BUFFER);
		gl.readBuffer(GL_BACK);
		gl.bindFramebuffer(kDrawFramebuffer, into);
		gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
		gl.readBuffer(buffer.name);
	}
	void Compare(const uint8_t* rows) noexcept
	{
		InterfaceRule::Cells differ;
		constexpr size_t kCells = InterfaceRule::kAcross * InterfaceRule::kDown;
		for (size_t i = 0u; i < kCells; ++i)
			for (size_t c = 0u; c < 3u; ++c)
				if (std::abs(rows[i * 4u + c] - rows[(kCells + i) * 4u + c]) > 10)
					differ.set(i);
		rule.Compared(differ);
	}

	std::atomic<DWORD> thread{ 0u }; // that shows the game's pictures. 0: nothing is looked for
	// The state of OpenGL that says what a draw is, as far as it's known
	bool known = false, blend = false, depth = false, always = false;
	GLuint drawn = 0u;
	GLsizei width = 0, height = 0;
	GLuint textures[kTextures]{}, framebuffers[kTextures]{};
	Look looks[4];
	InterfaceRule rule;
	uint32_t turn = 0u;
	Said said = Said::Nothing;
};
BeforeInterface& gBefore = *new BeforeInterface; // the hooks may be called as long as the process is there

class Copier
{
public:
	uint64_t Taken() const noexcept { return bridge.Taken(); }
	void Drawn(uint64_t number, uint32_t ms) noexcept
	{
		if (bridge.Given(number))
			return;
		// What the game has drawn for this picture may still be with its driver. Left there, the graphics card would have nothing to do when
		// it is through with the picture before
		gl.flush();
		if (buffers[0])
			HandOn(number, ms * 1'000'000ull);
		bridge.Drawn(number, ms);
	}
	LUID Adapter() const noexcept { return bridge.Adapter(); }

	// What there is once per context
	bool Prepare(HGLRC c) noexcept
	{
		if (context == c)
			return bridge.Device() != nullptr;
		Forget();
		context = c;
		Driver(gl.genFramebuffers, "glGenFramebuffers", "glGenFramebuffersEXT");
		Driver(gl.deleteFramebuffers, "glDeleteFramebuffers", "glDeleteFramebuffersEXT");
		Driver(gl.bindFramebuffer, "glBindFramebuffer", "glBindFramebufferEXT");
		Driver(gl.framebufferTexture2D, "glFramebufferTexture2D", "glFramebufferTexture2DEXT");
		Driver(gl.checkFramebufferStatus, "glCheckFramebufferStatus", "glCheckFramebufferStatusEXT");
		Driver(gl.blitFramebuffer, "glBlitFramebuffer", "glBlitFramebufferEXT");
		Driver(gl.genBuffers, "glGenBuffers");
		Driver(gl.deleteBuffers, "glDeleteBuffers");
		Driver(gl.bindBuffer, "glBindBuffer");
		Driver(gl.bufferData, "glBufferData");
		Driver(gl.mapBuffer, "glMapBuffer");
		Driver(gl.unmapBuffer, "glUnmapBuffer");
		Driver(gl.fenceSync, "glFenceSync");
		Driver(gl.clientWaitSync, "glClientWaitSync");
		Driver(gl.deleteSync, "glDeleteSync");
		Driver(gl.getUnsignedBytev, "glGetUnsignedBytevEXT");
		Driver(gl.dxOpenDevice, "wglDXOpenDeviceNV");
		Driver(gl.dxCloseDevice, "wglDXCloseDeviceNV");
		Driver(gl.dxRegisterObject, "wglDXRegisterObjectNV");
		Driver(gl.dxUnregisterObject, "wglDXUnregisterObjectNV");
		Driver(gl.dxLockObjects, "wglDXLockObjectsNV");
		Driver(gl.dxUnlockObjects, "wglDXUnlockObjectsNV");

		LUID luid{};
		if (gl.getUnsignedBytev)
		{
			static_assert(sizeof(luid) == 8u); // GL_LUID_SIZE_EXT
			gl.getUnsignedBytev(kDeviceLuid, reinterpret_cast<GLubyte*>(&luid));
			if (gl.getError() != GL_NO_ERROR)
				luid = {};
		}
		return ((luid.LowPart || luid.HighPart) && bridge.Start(&luid)) || bridge.Start(nullptr);
	}

	bool Open(uint32_t w, uint32_t h, const Shared& s) noexcept
	{
		Drop();
		if (!bridge.Open(s))
			return false;
		width = static_cast<GLsizei>(w);
		height = static_cast<GLsizei>(h);
		const bool both = s.without[0] && gBefore.Open(width, height);
		if (Share(both))
			FrontLog("OpenGL: the picture goes through a shared texture");
		else
		{
			DropPictures();
			if (gl.genBuffers && gl.deleteBuffers && gl.bindBuffer && gl.bufferData && gl.mapBuffer && gl.unmapBuffer && gl.fenceSync && gl.clientWaitSync && gl.deleteSync)
			{
				const Bound pack(kPixelPackBufferBinding);
				for (GLuint* const all : { buffers, both ? buffersWithout : nullptr })
				{
					if (!all)
						continue;
					gl.genBuffers(static_cast<GLsizei>(kSlots), all);
					for (uint32_t i = 0; i < kSlots; ++i)
					{
						gl.bindBuffer(kPixelPackBuffer, all[i]);
						gl.bufferData(kPixelPackBuffer, static_cast<ptrdiff_t>(w) * h * 4, nullptr, kStreamRead);
					}
				}
				gl.bindBuffer(kPixelPackBuffer, pack.name);
			}
			else
				rows.resize(static_cast<size_t>(w) * h * 4u);
			FrontLog("OpenGL: the picture goes through system memory%s", buffers[0] ? ", one present later" : "");
		}
		return true;
	}

	// without: whether the picture as it was before its interface goes with it
	bool Copy(uint32_t slot, uint64_t number, bool& without) noexcept
	{
		without = (texturesWithout[0] || buffersWithout[0]) && gBefore.Shown();
		if (framebuffer)
			return Blit(slot, number, without);
		return Read(slot, number, without);
	}

	// The context that all of it is in is gone, or not the current one: names and handles mean nothing any more
	void Forget() noexcept
	{
		context = nullptr;
		framebuffer = 0u;
		interop = nullptr;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			objects[i] = objectsWithout[i] = nullptr;
			textures[i] = buffers[i] = texturesWithout[i] = buffersWithout[i] = 0u;
			fences[i] = nullptr;
			there[i].Reset();
			thereWithout[i].Reset();
		}
		rows.clear();
		gBefore.Forget();
		bridge.Close();
	}

private:
	bool Share(bool both) noexcept
	{
		if (!gl.dxOpenDevice || !gl.dxCloseDevice || !gl.dxRegisterObject || !gl.dxUnregisterObject || !gl.dxLockObjects || !gl.dxUnlockObjects ||
			!gl.genFramebuffers || !gl.deleteFramebuffers || !gl.bindFramebuffer || !gl.framebufferTexture2D || !gl.checkFramebufferStatus || !gl.blitFramebuffer)
			return false;
		interop = gl.dxOpenDevice(bridge.Device());
		if (!interop)
			return false;
		D3D11_TEXTURE2D_DESC d{};
		d.Width = static_cast<UINT>(width);
		d.Height = static_cast<UINT>(height);
		d.MipLevels = d.ArraySize = 1u;
		d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
		d.SampleDesc.Count = 1u;
		d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
		gl.genTextures(static_cast<GLsizei>(kSlots), textures);
		if (both)
			gl.genTextures(static_cast<GLsizei>(kSlots), texturesWithout);
		for (uint32_t i = 0; i < kSlots * (both ? 2u : 1u); ++i)
		{
			const uint32_t k = i % kSlots;
			ComPtr<ID3D11Texture2D>& texture = i < kSlots ? there[k] : thereWithout[k];
			if (FAILED(bridge.Device()->CreateTexture2D(&d, nullptr, &texture)))
				return false;
			HANDLE& object = i < kSlots ? objects[k] : objectsWithout[k];
			object = gl.dxRegisterObject(interop, texture.Get(), i < kSlots ? textures[k] : texturesWithout[k], GL_TEXTURE_2D, kWriteDiscard);
			if (!object)
				return false;
		}
		gl.genFramebuffers(1, &framebuffer);
		// Once to see whether the driver means it
		while (gl.getError() != GL_NO_ERROR)
			;
		return Draw(objects[0], textures[0], 0u) && gl.getError() == GL_NO_ERROR;
	}

	// from: a framebuffer. 0: the back buffer
	bool Draw(HANDLE& object, GLuint texture, GLuint from) noexcept
	{
		if (!gl.dxLockObjects(interop, 1, &object))
			return false;
		bool ok = false;
		{
			const Without scissor(GL_SCISSOR_TEST), srgb(kFramebufferSrgb); // both change what a blit writes
			const Framebuffers bound;
			gl.bindFramebuffer(kReadFramebuffer, from);
			const Bound buffer(GL_READ_BUFFER);
			gl.readBuffer(from ? kColorAttachment0 : GL_BACK);
			gl.bindFramebuffer(kDrawFramebuffer, framebuffer);
			gl.framebufferTexture2D(kDrawFramebuffer, kColorAttachment0, GL_TEXTURE_2D, texture, 0);
			ok = gl.checkFramebufferStatus(kDrawFramebuffer) == kFramebufferComplete;
			if (ok)
				gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
			gl.readBuffer(buffer.name);
		}
		return gl.dxUnlockObjects(interop, 1, &object) != FALSE && ok;
	}

	bool Blit(uint32_t slot, uint64_t number, bool& without) noexcept
	{
		const uint32_t i = turn++ % kSlots;
		without = without && Draw(objectsWithout[i], texturesWithout[i], gBefore.Kept()) && bridge.CopyWithout(thereWithout[i].Get(), slot);
		return Draw(objects[i], textures[i], 0u) && bridge.Copy(there[i].Get(), slot, number);
	}

	void ReadBack(void* to, GLuint from = 0u) noexcept
	{
		const BeforeInterface::Packed rows;
		const Bound read(gl.bindFramebuffer ? kReadFramebufferBinding : GL_READ_BUFFER);
		if (gl.bindFramebuffer)
			gl.bindFramebuffer(kReadFramebuffer, from);
		const Bound buffer(GL_READ_BUFFER);
		gl.readBuffer(from ? kColorAttachment0 : GL_BACK);
		gl.readPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, to);
		gl.readBuffer(buffer.name);
		if (gl.bindFramebuffer)
			gl.bindFramebuffer(kReadFramebuffer, read.name);
	}

	// The pictures up to this one from their buffers to their slots, oldest first, as far as the GPU is done with them within the time
	void HandOn(uint64_t upTo, uint64_t nanoseconds) noexcept
	{
		const Bound pack(kPixelPackBufferBinding);
		for (uint32_t n = 0; n < kSlots; ++n)
		{
			const uint32_t i = (turn + n) % kSlots;
			if (!fences[i])
				continue;
			if (waiting[i].number > upTo)
				break;
			const GLenum state = gl.clientWaitSync(fences[i], kSyncFlush, nanoseconds);
			if (state != kAlreadySignaled && state != kConditionSatisfied)
				break;
			gl.deleteSync(fences[i]);
			fences[i] = nullptr;
			if (waiting[i].without)
			{
				gl.bindBuffer(kPixelPackBuffer, buffersWithout[i]);
				if (const void* data = gl.mapBuffer(kPixelPackBuffer, kReadOnly))
				{
					bridge.WriteWithout(data, static_cast<uint32_t>(width) * 4u, waiting[i].slot);
					gl.unmapBuffer(kPixelPackBuffer);
				}
			}
			gl.bindBuffer(kPixelPackBuffer, buffers[i]);
			if (const void* data = gl.mapBuffer(kPixelPackBuffer, kReadOnly))
			{
				bridge.Write(data, static_cast<uint32_t>(width) * 4u, waiting[i].slot, waiting[i].number);
				gl.unmapBuffer(kPixelPackBuffer);
			}
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
	}

	bool Read(uint32_t slot, uint64_t number, bool& without) noexcept
	{
		const uint32_t pitch = static_cast<uint32_t>(width) * 4u;
		if (!buffers[0])
		{
			without = false;
			ReadBack(rows.data());
			return bridge.Write(rows.data(), pitch, slot, number);
		}
		HandOn(number, 0u);
		const Bound pack(kPixelPackBufferBinding);
		const uint32_t i = turn % kSlots;
		const bool room = !fences[i]; // if not, the GPU is that far behind: leave this picture out
		if (room)
		{
			++turn;
			gl.bindBuffer(kPixelPackBuffer, buffers[i]);
			ReadBack(nullptr);
			if (without)
			{
				gl.bindBuffer(kPixelPackBuffer, buffersWithout[i]);
				ReadBack(nullptr, gBefore.Kept());
			}
			fences[i] = gl.fenceSync(kSyncGpuCommandsComplete, 0u);
			waiting[i] = { slot, number, without };
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
		return room && fences[i];
	}

	// With the context that it was made in
	void Drop() noexcept
	{
		DropPictures();
		gBefore.Drop();
		bridge.Close();
	}
	void DropPictures() noexcept
	{
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			if (objects[i])
				gl.dxUnregisterObject(interop, objects[i]);
			if (objectsWithout[i])
				gl.dxUnregisterObject(interop, objectsWithout[i]);
			if (fences[i])
				gl.deleteSync(fences[i]);
			objects[i] = objectsWithout[i] = nullptr;
			fences[i] = nullptr;
			there[i].Reset();
			thereWithout[i].Reset();
		}
		if (framebuffer)
			gl.deleteFramebuffers(1, &framebuffer);
		for (GLuint* const all : { textures, texturesWithout })
			if (all[0])
				gl.deleteTextures(static_cast<GLsizei>(kSlots), all);
		for (GLuint* const all : { buffers, buffersWithout })
			if (all[0])
				gl.deleteBuffers(static_cast<GLsizei>(kSlots), all);
		if (interop)
			gl.dxCloseDevice(interop);
		framebuffer = 0u;
		interop = nullptr;
		for (GLuint* const all : { textures, texturesWithout, buffers, buffersWithout })
			std::fill_n(all, kSlots, 0u);
		rows.clear();
	}

	struct Waiting
	{
		uint32_t slot = 0u;
		uint64_t number = 0u;
		bool without = false;
	};

	HGLRC context = nullptr;
	Bridge11 bridge;
	GLsizei width = 0, height = 0;
	uint32_t turn = 0u;
	HANDLE interop = nullptr, objects[kSlots]{}, objectsWithout[kSlots]{};
	ComPtr<ID3D11Texture2D> there[kSlots], thereWithout[kSlots];
	GLuint framebuffer = 0u, textures[kSlots]{}, buffers[kSlots]{}, texturesWithout[kSlots]{}, buffersWithout[kSlots]{};
	GLsync fences[kSlots]{};
	Waiting waiting[kSlots];
	std::vector<uint8_t> rows;
};

std::mutex gMutex; // gCopier
Copier& gCopier = *new Copier;

void OnSwap(HDC dc) noexcept
{
	Front& front = Front::Get();
	const HGLRC context = front.Active() && gCurrentContext ? gCurrentContext() : nullptr;
	const HWND window = context && gCurrentDc() == dc ? WindowFromDC(dc) : nullptr;
	RECT client{};
	DWORD owner = 0;
	if (!window || !GetClientRect(window, &client) || client.right < 320 || client.bottom < 200)
		return;
	GetWindowThreadProcessId(window, &owner);
	if (owner != GetCurrentProcessId() || !front.Mine(window, Api::OpenGL, window, static_cast<uint32_t>(client.right), static_cast<uint32_t>(client.bottom)))
		return;
	if (front.Borderless() && KeepShared(window))
		return; // it has another size with the next picture

	std::scoped_lock lock(gMutex);
	if (!gCopier.Prepare(context))
		return;
	Picture p{};
	p.api = Api::OpenGL;
	p.window = window;
	p.width = static_cast<uint32_t>(client.right);
	p.height = static_cast<uint32_t>(client.bottom);
	p.format = DXGI_FORMAT_R8G8B8A8_UNORM;
	p.colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	p.flags = kRequestBottomUp | (WantsInterface() ? kRequestWithout : 0u);
	p.adapter = gCopier.Adapter();
	switch (front.Next(p, gCopier.Taken(), [](uint64_t number, uint32_t ms) { gCopier.Drawn(number, ms); }))
	{
	case Step::Open:
		front.Opened(gCopier.Open(p.width, p.height, front.Handles()));
		break;
	case Step::Copy:
	{
		bool without = false;
		if (gCopier.Copy(front.Slot(), front.Number(), without))
		{
			front.Without(without);
			front.Handed();
		}
		break;
	}
	default:
		break;
	}
}

BOOL WINAPI HookSwapBuffers(HDC dc)
{
	if (Inside::Now())
		return gSwapBuffers(dc);
	Inside inside; // it calls wglSwapBuffers
	OnSwap(dc);
	return gSwapBuffers(dc);
}
BOOL WINAPI HookWglSwapBuffers(HDC dc)
{
	if (Inside::Now())
		return gWglSwapBuffers(dc);
	Inside inside;
	OnSwap(dc);
	return gWglSwapBuffers(dc);
}
BOOL WINAPI HookWglSwapLayerBuffers(HDC dc, UINT planes)
{
	if (Inside::Now())
		return gWglSwapLayerBuffers(dc, planes);
	Inside inside;
	if (planes & WGL_SWAP_MAIN_PLANE)
		OnSwap(dc);
	return gWglSwapLayerBuffers(dc, planes);
}

// What says where the interface begins: only with FindInterface=1. The front's own calls don't count
void OnDraw(bool copies = false) noexcept
{
	if (!gBefore.Watches())
		return;
	Inside inside;
	std::scoped_lock lock(gMutex);
	gBefore.Draw(copies);
}
// opengl32.dll's own functions
decltype(&glEnable) gEnable = nullptr;
decltype(&glDisable) gDisable = nullptr;
decltype(&glDepthFunc) gDepthFunc = nullptr;
decltype(&glPopAttrib) gPopAttrib = nullptr;
decltype(&glBegin) gBegin = nullptr;
decltype(&glCallList) gCallList = nullptr;
decltype(&glCallLists) gCallLists = nullptr;
decltype(&glDrawArrays) gDrawArrays = nullptr;
decltype(&glDrawElements) gDrawElements = nullptr;
decltype(&wglMakeCurrent) gMakeCurrent = nullptr;
void APIENTRY HookEnable(GLenum cap)
{
	gEnable(cap);
	if (gBefore.Watches())
		gBefore.Switch(cap, true);
}
void APIENTRY HookDisable(GLenum cap)
{
	gDisable(cap);
	if (gBefore.Watches())
		gBefore.Switch(cap, false);
}
void APIENTRY HookDepthFunc(GLenum function)
{
	gDepthFunc(function);
	if (gBefore.Watches())
		gBefore.DepthBy(function);
}
void APIENTRY HookPopAttrib()
{
	gPopAttrib();
	if (gBefore.Watches())
		gBefore.Unknown();
}
void APIENTRY HookBegin(GLenum mode)
{
	OnDraw();
	gBegin(mode);
}
void APIENTRY HookCallList(GLuint list)
{
	OnDraw();
	gCallList(list);
	if (gBefore.Watches())
		gBefore.Unknown(); // a list can have changed the state
}
void APIENTRY HookCallLists(GLsizei count, GLenum type, const GLvoid* lists)
{
	OnDraw();
	gCallLists(count, type, lists);
	if (gBefore.Watches())
		gBefore.Unknown();
}
void APIENTRY HookDrawArrays(GLenum mode, GLint first, GLsizei count)
{
	OnDraw();
	gDrawArrays(mode, first, count);
}
void APIENTRY HookDrawElements(GLenum mode, GLsizei count, GLenum type, const GLvoid* indices)
{
	OnDraw();
	gDrawElements(mode, count, type, indices);
}
BOOL WINAPI HookMakeCurrent(HDC dc, HGLRC context)
{
	const BOOL ok = gMakeCurrent(dc, context);
	if (gBefore.Watches())
		gBefore.Unknown();
	return ok;
}

// The driver's own functions: the game asks for them by name, and gets the ones here, which go on to the driver's. N: one for each name
template <int N, class... A>
struct Drawing
{
	static inline void(APIENTRY* original)(A...) = nullptr;
	static void APIENTRY Call(A... a)
	{
		OnDraw();
		original(a...);
	}
};
template <int N>
struct Binding
{
	static inline void(APIENTRY* original)(GLenum, GLuint) = nullptr;
	static void APIENTRY Call(GLenum target, GLuint name)
	{
		original(target, name);
		if (gBefore.Watches())
			gBefore.Target(target, name);
	}
};
template <int N>
struct Blitting
{
	static inline void(APIENTRY* original)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum) = nullptr;
	static void APIENTRY Call(GLint a, GLint b, GLint c, GLint d, GLint e, GLint f, GLint g, GLint h, GLbitfield mask, GLenum filter)
	{
		if ((mask & GL_COLOR_BUFFER_BIT) != 0u)
			OnDraw(true);
		original(a, b, c, d, e, f, g, h, mask, filter);
	}
};
struct Known
{
	const char* name;
	void* mine;
	void** original;
};
template <class Hooked>
Known Of(const char* name) noexcept
{
	return { name, reinterpret_cast<void*>(&Hooked::Call), reinterpret_cast<void**>(&Hooked::original) };
}
using Range = const void*;
const Known kKnown[] = {
	Of<Binding<0>>("glBindFramebuffer"),
	Of<Binding<1>>("glBindFramebufferEXT"),
	Of<Blitting<0>>("glBlitFramebuffer"),
	Of<Blitting<1>>("glBlitFramebufferEXT"),
	Of<Drawing<0, GLenum, GLint, GLsizei>>("glDrawArrays"), // some ask for these, too
	Of<Drawing<1, GLenum, GLsizei, GLenum, Range>>("glDrawElements"),
	Of<Drawing<2, GLenum, GLuint, GLuint, GLsizei, GLenum, Range>>("glDrawRangeElements"),
	Of<Drawing<3, GLenum, GLuint, GLuint, GLsizei, GLenum, Range>>("glDrawRangeElementsEXT"),
	Of<Drawing<4, GLenum, GLsizei, GLenum, Range, GLint>>("glDrawElementsBaseVertex"),
	Of<Drawing<5, GLenum, GLuint, GLuint, GLsizei, GLenum, Range, GLint>>("glDrawRangeElementsBaseVertex"),
	Of<Drawing<6, GLenum, const GLint*, const GLsizei*, GLsizei>>("glMultiDrawArrays"),
	Of<Drawing<7, GLenum, const GLsizei*, GLenum, const Range*, GLsizei>>("glMultiDrawElements"),
	Of<Drawing<8, GLenum, const GLsizei*, GLenum, const Range*, GLsizei, const GLint*>>("glMultiDrawElementsBaseVertex"),
	Of<Drawing<9, GLenum, GLint, GLsizei, GLsizei>>("glDrawArraysInstanced"),
	Of<Drawing<10, GLenum, GLsizei, GLenum, Range, GLsizei>>("glDrawElementsInstanced"),
	Of<Drawing<11, GLenum, GLsizei, GLenum, Range, GLsizei, GLint>>("glDrawElementsInstancedBaseVertex"),
	Of<Drawing<12, GLenum, GLint, GLsizei, GLsizei, GLuint>>("glDrawArraysInstancedBaseInstance"),
	Of<Drawing<13, GLenum, GLsizei, GLenum, Range, GLsizei, GLuint>>("glDrawElementsInstancedBaseInstance"),
	Of<Drawing<14, GLenum, GLsizei, GLenum, Range, GLsizei, GLint, GLuint>>("glDrawElementsInstancedBaseVertexBaseInstance"),
	Of<Drawing<15, GLenum, Range>>("glDrawArraysIndirect"),
	Of<Drawing<16, GLenum, GLenum, Range>>("glDrawElementsIndirect"),
	Of<Drawing<17, GLenum, Range, GLsizei, GLsizei>>("glMultiDrawArraysIndirect"),
	Of<Drawing<18, GLenum, GLenum, Range, GLsizei, GLsizei>>("glMultiDrawElementsIndirect"),
};
decltype(gGetProcAddress) gDriversFunction = nullptr;
PROC WINAPI HookGetProcAddress(LPCSTR name)
{
	const PROC p = gDriversFunction(name);
	const auto value = reinterpret_cast<intptr_t>(p);
	if ((value >= -1 && value <= 3) || !name || Inside::Now())
		return p;
	for (const Known& k : kKnown)
		if (std::strcmp(k.name, name) == 0)
		{
			*k.original = reinterpret_cast<void*>(p);
			return reinterpret_cast<PROC>(k.mine);
		}
	return p;
}

bool WatchDraws(HMODULE dll) noexcept
{
	const auto hook = [dll](const char* name, auto mine, auto& original) { return HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, name)), mine, original, name); };
	return hook("glEnable", &HookEnable, gEnable) && hook("glDisable", &HookDisable, gDisable) && hook("glDepthFunc", &HookDepthFunc, gDepthFunc) &&
		hook("glPopAttrib", &HookPopAttrib, gPopAttrib) && hook("glBegin", &HookBegin, gBegin) && hook("glCallList", &HookCallList, gCallList) &&
		hook("glCallLists", &HookCallLists, gCallLists) && hook("glDrawArrays", &HookDrawArrays, gDrawArrays) && hook("glDrawElements", &HookDrawElements, gDrawElements) &&
		hook("wglMakeCurrent", &HookMakeCurrent, gMakeCurrent) && hook("wglGetProcAddress", &HookGetProcAddress, gDriversFunction);
}
} // namespace

void InstallOpenGlFront() noexcept
{
	const HMODULE dll = SystemDll(L"opengl32.dll");
	gCurrentContext = Export<decltype(gCurrentContext)>(dll, "wglGetCurrentContext");
	gCurrentDc = Export<decltype(gCurrentDc)>(dll, "wglGetCurrentDC");
	gGetProcAddress = Export<decltype(gGetProcAddress)>(dll, "wglGetProcAddress");
	const auto get = [dll](auto& function, const char* name) noexcept {
		function = Export<std::remove_reference_t<decltype(function)>>(dll, name);
		return function != nullptr;
	};
	const bool all = gCurrentContext && gCurrentDc && gGetProcAddress && get(gl.getIntegerv, "glGetIntegerv") && get(gl.isEnabled, "glIsEnabled") && get(gl.enable, "glEnable") &&
		get(gl.disable, "glDisable") && get(gl.getError, "glGetError") && get(gl.flush, "glFlush") && get(gl.readBuffer, "glReadBuffer") && get(gl.readPixels, "glReadPixels") &&
		get(gl.pixelStorei, "glPixelStorei") && get(gl.genTextures, "glGenTextures") && get(gl.deleteTextures, "glDeleteTextures") &&
		get(gl.bindTexture, "glBindTexture") && get(gl.texImage2D, "glTexImage2D");
	if (!all)
	{
		gCurrentContext = nullptr;
		return;
	}
	const bool ok = HookFunction(reinterpret_cast<void*>(GetProcAddress(SystemDll(L"gdi32.dll"), "SwapBuffers")), &HookSwapBuffers, gSwapBuffers, "SwapBuffers") &&
		HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "wglSwapBuffers")), &HookWglSwapBuffers, gWglSwapBuffers, "wglSwapBuffers") &&
		HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "wglSwapLayerBuffers")), &HookWglSwapLayerBuffers, gWglSwapLayerBuffers, "wglSwapLayerBuffers");
	FrontLog("OpenGL: %s", ok ? "ready" : "not all hooks are in");
	if (ok && WantsInterface() && !WatchDraws(dll))
		FrontLog("OpenGL: the interface isn't looked for");
}

} // namespace xemfg_standalone
