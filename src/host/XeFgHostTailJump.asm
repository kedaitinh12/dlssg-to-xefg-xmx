; x64 MASM tail-jump stubs for host XeFG exports.
; Preserves rcx/rdx and Win64 x64 unwind metadata (PROC FRAME), runs C++ Pre*
; (noexcept, extern "C"), then tail-jumps (jmp rax) to real libxess_fg.dll so
; _ReturnAddress() stays in the caller (e.g. OptiScaler's FromOptiScaler check).

EXTERN XeFgHost_PreSetEnabled : PROC
EXTERN XeFgHost_PreSetLatencyReduction : PROC

.code

xefgSwapChainSetEnabled_Stub PROC FRAME
	push	rcx
	.pushreg rcx
	push	rdx
	.pushreg rdx
	sub		rsp, 28h
	.allocstack 28h
	.endprolog

	call	XeFgHost_PreSetEnabled

	add		rsp, 28h
	pop		rdx
	pop		rcx
	test	rax, rax
	jz		short set_enabled_uninit
	jmp		rax

set_enabled_uninit:
	mov		eax, -1 ; XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED
	ret
xefgSwapChainSetEnabled_Stub ENDP

xefgSwapChainSetLatencyReduction_Stub PROC FRAME
	push	rcx
	.pushreg rcx
	push	rdx
	.pushreg rdx
	sub		rsp, 28h
	.allocstack 28h
	.endprolog

	call	XeFgHost_PreSetLatencyReduction

	add		rsp, 28h
	pop		rdx
	pop		rcx
	test	rax, rax
	jz		short set_latency_uninit
	jmp		rax

set_latency_uninit:
	mov		eax, -1 ; XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED
	ret
xefgSwapChainSetLatencyReduction_Stub ENDP

END
