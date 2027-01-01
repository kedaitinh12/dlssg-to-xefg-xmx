// Wave32 RDNA3 has two identical 16-byte operands per column. The consumer
// tensors use consecutive groups of eight channels, as on gfx1201.
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_KHR_shader_subgroup_basic : require

uvec4 pairWords(uvec2 localWords) {
    uvec2 peer = subgroupShuffleXor(localWords, 16);
    return gl_SubgroupInvocationID < 16 ? uvec4(localWords,peer) : uvec4(peer,localWords);
}

#ifdef P0_EMULATE
// Recreate the even/odd ownership on RDNA4, then use the identical readback path.
#define P0_ELEMENT(m,i) emulatePair(int(m[2*((i)%4)]),int(m[2*((i)%4)+1]),(i)>=4)
int emulatePair(int evenValue,int oddValue,bool upperRows) {
    int partner = subgroupShuffleXor(gl_SubgroupInvocationID < 16 ? oddValue : evenValue,16);
    return upperRows ? (gl_SubgroupInvocationID < 16 ? partner : oddValue)
                     : (gl_SubgroupInvocationID < 16 ? evenValue : partner);
}
#define P0_COUNT 8
#define P0_START ((gl_SubgroupInvocationID/16)*8)
#else
#define P0_ELEMENT(m,i) int(m[i])
#define P0_COUNT 16
#define P0_START 0u
#endif

// Lane x has rows 0,2,...14, lane x+16 has rows 1,3,...15. Each pair
// exchanges rows 1,3,5,7 with 8,10,12,14. Keep the shuffle unconditional.
int contiguous(int lo,int hi,bool odd) {
    bool upper = gl_SubgroupInvocationID >= 16;
    int other = subgroupShuffleXor(upper ? lo : hi, 16);
    return upper == odd ? (upper ? hi : lo) : other;
}
#define P0_READ(m,j) contiguous(P0_ELEMENT(m,((j)/2)),P0_ELEMENT(m,(4+(j)/2)),((j)&1)!=0)
