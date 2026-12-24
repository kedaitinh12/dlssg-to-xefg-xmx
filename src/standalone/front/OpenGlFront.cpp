// SPDX-License-Identifier: GPL-3.0-or-later
//
// OpenGL: the picture is the back buffer where the game calls SwapBuffers. It is drawn into a texture that the front's own Direct3D 11 device
// (Bridge11.h) shares with OpenGL (WGL_NV_DX_interop2, which the drivers for NVIDIA, AMD and Intel have) and stays on the GPU. Without that
// it goes through system memory. The first row is the lowest one, the host turns the picture over.
//
// opengl32.dll isn't linked: most games don't use it.

#include "Bridge11.h"
#include "Hooks.h"

#include <GL/gl.h>

#include <algorithm>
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
		if (Share())
			FrontLog("OpenGL: the picture goes through a shared texture");
		else
		{
			Drop(false);
			if (gl.genBuffers && gl.deleteBuffers && gl.bindBuffer && gl.bufferData && gl.mapBuffer && gl.unmapBuffer && gl.fenceSync && gl.clientWaitSync && gl.deleteSync)
			{
				const Bound pack(kPixelPackBufferBinding);
				gl.genBuffers(static_cast<GLsizei>(kSlots), buffers);
				for (const GLuint b : buffers)
				{
					gl.bindBuffer(kPixelPackBuffer, b);
					gl.bufferData(kPixelPackBuffer, static_cast<ptrdiff_t>(w) * h * 4, nullptr, kStreamRead);
				}
				gl.bindBuffer(kPixelPackBuffer, pack.name);
			}
			else
				rows.resize(static_cast<size_t>(w) * h * 4u);
			FrontLog("OpenGL: the picture goes through system memory%s", buffers[0] ? ", one present later" : "");
		}
		return true;
	}

	bool Copy(uint32_t slot, uint64_t number) noexcept
	{
		if (framebuffer)
			return Blit(slot, number);
		return Read(slot, number);
	}

	// The context that all of it is in is gone, or not the current one: names and handles mean nothing any more
	void Forget() noexcept
	{
		context = nullptr;
		framebuffer = 0u;
		interop = nullptr;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			objects[i] = nullptr;
			textures[i] = buffers[i] = 0u;
			fences[i] = nullptr;
			there[i].Reset();
		}
		rows.clear();
		bridge.Close();
	}

private:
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

	bool Share() noexcept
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
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			if (FAILED(bridge.Device()->CreateTexture2D(&d, nullptr, &there[i])))
				return false;
			objects[i] = gl.dxRegisterObject(interop, there[i].Get(), textures[i], GL_TEXTURE_2D, kWriteDiscard);
			if (!objects[i])
				return false;
		}
		gl.genFramebuffers(1, &framebuffer);
		// Once to see whether the driver means it
		while (gl.getError() != GL_NO_ERROR)
			;
		return Draw(0u) && gl.getError() == GL_NO_ERROR;
	}

	bool Draw(uint32_t i) noexcept
	{
		if (!gl.dxLockObjects(interop, 1, &objects[i]))
			return false;
		bool ok = false;
		{
			const Without scissor(GL_SCISSOR_TEST), srgb(kFramebufferSrgb); // both change what a blit writes
			const Bound draw(kDrawFramebufferBinding), read(kReadFramebufferBinding);
			gl.bindFramebuffer(kReadFramebuffer, 0u);
			const Bound buffer(GL_READ_BUFFER);
			gl.readBuffer(GL_BACK);
			gl.bindFramebuffer(kDrawFramebuffer, framebuffer);
			gl.framebufferTexture2D(kDrawFramebuffer, kColorAttachment0, GL_TEXTURE_2D, textures[i], 0);
			ok = gl.checkFramebufferStatus(kDrawFramebuffer) == kFramebufferComplete;
			if (ok)
				gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
			gl.readBuffer(buffer.name);
			gl.bindFramebuffer(kReadFramebuffer, read.name);
			gl.bindFramebuffer(kDrawFramebuffer, draw.name);
		}
		return gl.dxUnlockObjects(interop, 1, &objects[i]) != FALSE && ok;
	}

	bool Blit(uint32_t slot, uint64_t number) noexcept
	{
		const uint32_t i = turn++ % kSlots;
		return Draw(i) && bridge.Copy(there[i].Get(), slot, number);
	}

	void ReadBack(void* to) noexcept
	{
		static constexpr GLenum kPack[] = { GL_PACK_ALIGNMENT, GL_PACK_ROW_LENGTH, GL_PACK_SKIP_ROWS, GL_PACK_SKIP_PIXELS };
		static constexpr GLint kMine[] = { 4, 0, 0, 0 };
		GLint before[std::size(kPack)]{};
		for (size_t i = 0; i < std::size(kPack); ++i)
		{
			gl.getIntegerv(kPack[i], &before[i]);
			gl.pixelStorei(kPack[i], kMine[i]);
		}
		const Bound read(gl.bindFramebuffer ? kReadFramebufferBinding : GL_READ_BUFFER);
		if (gl.bindFramebuffer)
			gl.bindFramebuffer(kReadFramebuffer, 0u);
		const Bound buffer(GL_READ_BUFFER);
		gl.readBuffer(GL_BACK);
		gl.readPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, to);
		gl.readBuffer(buffer.name);
		if (gl.bindFramebuffer)
			gl.bindFramebuffer(kReadFramebuffer, read.name);
		for (size_t i = 0; i < std::size(kPack); ++i)
			gl.pixelStorei(kPack[i], before[i]);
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
			gl.bindBuffer(kPixelPackBuffer, buffers[i]);
			if (const void* data = gl.mapBuffer(kPixelPackBuffer, kReadOnly))
			{
				bridge.Write(data, static_cast<uint32_t>(width) * 4u, waiting[i].slot, waiting[i].number);
				gl.unmapBuffer(kPixelPackBuffer);
			}
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
	}

	bool Read(uint32_t slot, uint64_t number) noexcept
	{
		const uint32_t pitch = static_cast<uint32_t>(width) * 4u;
		if (!buffers[0])
		{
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
			fences[i] = gl.fenceSync(kSyncGpuCommandsComplete, 0u);
			waiting[i] = { slot, number };
		}
		gl.bindBuffer(kPixelPackBuffer, pack.name);
		return room && fences[i];
	}

	// With the context that it was made in
	void Drop(bool bridgeToo = true) noexcept
	{
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			if (objects[i])
				gl.dxUnregisterObject(interop, objects[i]);
			if (fences[i])
				gl.deleteSync(fences[i]);
			objects[i] = nullptr;
			fences[i] = nullptr;
			there[i].Reset();
		}
		if (framebuffer)
			gl.deleteFramebuffers(1, &framebuffer);
		if (textures[0])
			gl.deleteTextures(static_cast<GLsizei>(kSlots), textures);
		if (buffers[0])
			gl.deleteBuffers(static_cast<GLsizei>(kSlots), buffers);
		if (interop)
			gl.dxCloseDevice(interop);
		framebuffer = 0u;
		interop = nullptr;
		std::fill(std::begin(textures), std::end(textures), 0u);
		std::fill(std::begin(buffers), std::end(buffers), 0u);
		rows.clear();
		if (bridgeToo)
			bridge.Close();
	}

	struct Waiting
	{
		uint32_t slot = 0u;
		uint64_t number = 0u;
	};

	HGLRC context = nullptr;
	Bridge11 bridge;
	GLsizei width = 0, height = 0;
	uint32_t turn = 0u;
	HANDLE interop = nullptr, objects[kSlots]{};
	ComPtr<ID3D11Texture2D> there[kSlots];
	GLuint framebuffer = 0u, textures[kSlots]{}, buffers[kSlots]{};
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
	p.flags = kRequestBottomUp;
	p.adapter = gCopier.Adapter();
	switch (front.Next(p, gCopier.Taken(), [](uint64_t number, uint32_t ms) { gCopier.Drawn(number, ms); }))
	{
	case Step::Open:
		front.Opened(gCopier.Open(p.width, p.height, front.Handles()));
		break;
	case Step::Copy:
		if (gCopier.Copy(front.Slot(), front.Number()))
			front.Handed();
		break;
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
		get(gl.pixelStorei, "glPixelStorei") && get(gl.genTextures, "glGenTextures") && get(gl.deleteTextures, "glDeleteTextures");
	if (!all)
	{
		gCurrentContext = nullptr;
		return;
	}
	const bool ok = HookFunction(reinterpret_cast<void*>(GetProcAddress(SystemDll(L"gdi32.dll"), "SwapBuffers")), &HookSwapBuffers, gSwapBuffers, "SwapBuffers") &&
		HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "wglSwapBuffers")), &HookWglSwapBuffers, gWglSwapBuffers, "wglSwapBuffers") &&
		HookFunction(reinterpret_cast<void*>(GetProcAddress(dll, "wglSwapLayerBuffers")), &HookWglSwapLayerBuffers, gWglSwapLayerBuffers, "wglSwapLayerBuffers");
	FrontLog("OpenGL: %s", ok ? "ready" : "not all hooks are in");
}

} // namespace xemfg_standalone
