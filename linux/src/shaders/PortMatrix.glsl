// Int8 16x16x16 cooperative matrices of a 32- or 64-invocation subgroup, for the network port's Vulkan kernels.
//
// VK_KHR_cooperative_matrix gives every invocation some elements of a matrix (m[i], i < m.length()), and
// VK_EXT_cooperative_matrix_maintenance1 says which: coopMatGetCoordinateEXT(m, i) is (row, column) of element i. The
// kernels read an accumulator's sums that way instead of storing it to memory, and take from the layout what
// PortMatrixSelfTest.comp checks on the GPU before any of them is used: invocation l owns OWNED elements of column
// l % 16, in rows (l / 16) * OWNED .. + OWNED - 1 (AMD's, RDNA4). So a kernel asks for the coordinates of element 0
// alone, an invocation's elements are whole dwords of the port's tensors (16 channel bytes per pixel), and
// invocation l ^ 16 has the other half of its pixel's channels.
//
// LANES (32 unless defined) is the subgroup size the kernels are built for, their pipelines require it with full
// subgroups. With 64 (RDNA4 only) invocation l owns OWNED = 4 elements of column l % 16, rows 4 * d .. 4 * d + 3 with
// d = 0, 2, 1, 3 for l / 16 = 0, 1, 2, 3 (RADV's GFX12 wave64 layout): one dword of its pixel's channels, and
// invocations l ^ 16, l ^ 32, l ^ 48 have dwords d ^ 2, d ^ 1, d ^ 3.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_cooperative_matrix_maintenance1 : require

#ifndef LANES
#define LANES 32
#endif
#ifndef RDNA3
#define RDNA3 0
#endif
#ifndef EMULATE_RDNA3
#define EMULATE_RDNA3 0
#endif

#define MatA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// 256 elements over the invocations of a subgroup
#if LANES == 64
#if RDNA3
#error RDNA3's wave64 layout is another one
#endif
#define OWNED 4
#elif LANES == 32
#define OWNED 8
#else
#error LANES is 32 or 64
#endif

// Arrays of matrices indexed in loops don't survive AMD's compiler, so the kernels' matrices are single variables and
// these repeat a statement over them: ALL_M(F, a, b) is F(a, b, 0) .. F(a, b, MT - 1), ALL_N the same up to NT and
// ALL_U up to BATCH. One family per nesting level, a macro can't expand inside itself
#define PORT_CAT_(a, b) a##b
#define PORT_CAT(a, b) PORT_CAT_(a, b)
#define REPM1(F, a, b) F(a, b, 0)
#define REPM2(F, a, b) REPM1(F, a, b) F(a, b, 1)
#define REPM3(F, a, b) REPM2(F, a, b) F(a, b, 2)
#define REPM4(F, a, b) REPM3(F, a, b) F(a, b, 3)
#define REPM5(F, a, b) REPM4(F, a, b) F(a, b, 4)
#define REPM6(F, a, b) REPM5(F, a, b) F(a, b, 5)
#define REPM7(F, a, b) REPM6(F, a, b) F(a, b, 6)
#define REPM8(F, a, b) REPM7(F, a, b) F(a, b, 7)
#define REPM9(F, a, b) REPM8(F, a, b) F(a, b, 8)
#define REPM10(F, a, b) REPM9(F, a, b) F(a, b, 9)
#define REPM11(F, a, b) REPM10(F, a, b) F(a, b, 10)
#define REPM12(F, a, b) REPM11(F, a, b) F(a, b, 11)
#define REPN1(F, a, b) F(a, b, 0)
#define REPN2(F, a, b) REPN1(F, a, b) F(a, b, 1)
#define REPN3(F, a, b) REPN2(F, a, b) F(a, b, 2)
#define REPN4(F, a, b) REPN3(F, a, b) F(a, b, 3)
#define REPU1(F, a, b) F(a, b, 0)
#define REPU2(F, a, b) REPU1(F, a, b) F(a, b, 1)
#define REPU3(F, a, b) REPU2(F, a, b) F(a, b, 2)
#define ALL_M(F, a, b) PORT_CAT(REPM, MT)(F, a, b)
#define ALL_N(F, a, b) PORT_CAT(REPN, NT)(F, a, b)
#define ALL_U(F, a, b) PORT_CAT(REPU, BATCH)(F, a, b)

// The OWNED elements of accumulator m this invocation owns
#if LANES == 64
#define OWNED_ELEMENTS(m) int[OWNED](m[0], m[1], m[2], m[3])
#else
#define OWNED_ELEMENTS(m) int[OWNED](m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7])
#endif

#if RDNA3
// Kernels built with RDNA3 are for AMD's other layout (RDNA3), which the self-test tells apart: invocation l owns the
// elements of column l % 16 in rows l / 16 + 2 * r, r < OWNED. An invocation then has every other channel of its
// pixel and invocation l ^ 16 the ones between, so a pixel's dwords take both. Nothing else differs: operands are
// loaded from memory and accumulators stored to it by their matrix coordinates.
//
// EMULATE_RDNA3 gives the kernels those elements on a GPU with the first layout, to check them there.
#if EMULATE_RDNA3
int[OWNED] Rdna3Elements(int own[OWNED])
{
	int other[OWNED];
	for (uint r = 0; r < OWNED; r++)
		other[r] = subgroupShuffleXor(own[r], 16);

	// Rows 0 .. 7 are the lower invocation's, 8 .. 15 the upper one's
	const bool lower = gl_SubgroupInvocationID < 16;
	return lower ? int[OWNED](own[0], own[2], own[4], own[6], other[0], other[2], other[4], other[6])
		: int[OWNED](other[1], other[3], other[5], other[7], own[1], own[3], own[5], own[7]);
}
#define OWNED_SUMS(m) Rdna3Elements(OWNED_ELEMENTS(m))
#else
#define OWNED_SUMS(m) OWNED_ELEMENTS(m)
#endif

// The 16 channel bytes of this invocation's pixel as 4 dwords, from the requantized bytes b of the sums it owns
// (b[r]: channel 2 * r + l / 16, in 0 .. 255) and the ones invocation l ^ 16 owns
uvec4 PixelDwords(uint b[OWNED])
{
	const uvec4 o = uvec4(b[0] | b[1] << 16, b[2] | b[3] << 16, b[4] | b[5] << 16, b[6] | b[7] << 16)
		<< (8 * (gl_SubgroupInvocationID / 16));
	return o | subgroupShuffleXor(o, 16);
}
#else
#define OWNED_SUMS(m) OWNED_ELEMENTS(m)
#endif
