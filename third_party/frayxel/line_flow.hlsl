// Film Line Flow profiles from lrylnx, PR #4. Shared by all three backends.

cbuffer Params : register(b0) { uint2 imageSize; uint2 unused; }
SamplerState bilinear : register(s0);
Texture2D<float2> luma : register(t2);
Texture2D<float4> vectors : register(t3);
#if defined(FX_FOUR_SRVS) || defined(__spirv__)
// D3D12 and Vulkan have four sampled images. t0 is free in this pass.
Texture2D<float4> lines : register(t0);
#else
Texture2D<float4> lines : register(t4);
#endif
#ifdef __spirv__
[[vk::image_format("unknown")]]
#endif
RWTexture2D<float4> dst : register(u0);
float2 readLuma(float2 p) { return luma.SampleLevel(bilinear,p/float2(imageSize),0); }

static const uint tilesX=8, tilesY=6, tileCount=48;
static const int span=160, radius=36, shifts=73, support=80, first=40;

groupshared float2 normalGrad[span], grad[span];
#ifdef __spirv__
[numthreads(16,10,1)]
#else
[numthreads(160,1,1)]
#endif
void lineProfiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint tile=group.x;
    const uint axis=tile/tileCount;
    const uint k=tile%tileCount;
    const float2 n=axis?float2(0,1):float2(1,0), t=n.yx;
    const float2 size=float2(imageSize);
    const float2 p=(float2(k%tilesX,k/tilesX)+.5f)*size/float2(tilesX,tilesY);
    const float2 q=p+(float(lane)-.5f*float(span-1))*n;
    float2 a=0, diff=0;
    for (int j=-8;j<=8;j+=4) {
        const float2 qp=q+float(j)*t;
        a+=readLuma(qp+n).xy-readLuma(qp-n).xy;
    }
    diff=readLuma(q+t).xy-readLuma(q-t).xy;
    normalGrad[lane]=a*.10f; grad[lane]=diff*.5f;
    GroupMemoryBarrierWithGroupSync();
    if (lane>=uint(shifts)) return;
    int d=int(lane)-radius;
    float skew=0;
    float xx=0, yy=0, xy=0, tx=0, ty=0, ac=0, ax=0;
    for (int i=first;i<first+support;++i) {
        float x=normalGrad[i].x, y=normalGrad[i+d].y;
        skew+=x*grad[i].x+y*grad[i+d].y;
        xx+=x*x; yy+=y*y; xy+=x*y;
        tx+=grad[i].x*grad[i].x; ty+=grad[i+d].y*grad[i+d].y;
        float z=normalGrad[i+abs(d)].x;
        ax+=z*z; ac+=x*z;
    }
    // Reject flat blocks and blocks with comparable tangent variation. Exclude
    // the first/last normal windows if they mostly see the clamped borders.
    float strength=smoothstep(.010f,.031f,sqrt(min(xx,yy)/float(support)));
    float anisotropy=smoothstep(1.45f,3.0f,sqrt((xx+yy)/max(.0003f,tx+ty)));
    // Directional gradient coupling estimates slope with no new luma reads.
    // Fade unreliable axis-aligned matches on slanted bars.
    anisotropy*=1-smoothstep(.055f,.105f,abs(skew)/max(.0003f,xx+yy));
    float valid=float(dot(p,n)>32.f && dot(size-p,n)>32.f);
    float corr=xy*rsqrt(max(5e-8f,xx*yy));
    float periodicity=ac*rsqrt(max(5e-8f,xx*ax));
    dst[uint2(lane,tile)]=float4(corr,strength*anisotropy*valid,periodicity,0);
}
// Row zero estimates global motion. Remaining rows pool one horizontal
// band for vertical rails, or one vertical band for horizontal rails.
uint tileIndex(uint axis, uint band, uint i) {
    if (!band) return i;
    return axis ? i*tilesX+band-1 : (band-1)*tilesX+i;
}
groupshared float r[shifts], coverage[shifts], period[tileCount];
#ifdef __spirv__
[numthreads(16,6,1)]
#else
[numthreads(96,1,1)]
#endif
void lineConsensus(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint axis=group.x, band=group.y;
    uint count=band==0 ? tileCount : (axis ? tilesY : tilesX);
    if (!axis && band>tilesY) return;
    if (lane<count) {
        float maximum=0;
        for (uint d=4;d<=uint(radius);++d) {
            maximum=max(maximum,vectors[uint2(d+radius,axis*tileCount+tileIndex(axis,band,lane))].z);
        }
        period[lane]=smoothstep(.29f,.57f,maximum);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane<uint(shifts)) {
        float v=0, z=0;
        for (uint i=0;i<count;++i) {
            const uint row=axis*tileCount+tileIndex(axis,band,i);
            float2 e=vectors[uint2(lane,row)].xy;
            float w=e.y*period[i];
            v+=w*e.x;
            z+=w;
        }
        r[lane]=v/max(z,.01f);
        coverage[lane]=z/float(count);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane!=0) return;
    uint best=radius;
    // Refine nearby peaks before comparing displacements. Discrete maxima can
    // penalize the right slat simply because its motion is between pixels.
    float peak=-2.f, runner=-2.f, shift=0;
    for (uint d=1;d<uint(shifts-1);++d) {
        float c=r[d], left=r[d-1], right=r[d+1];
        if (c<left || c<right) continue;
        float sub=clamp(.5f*(right-left)/max(.005f,2.f*c-left-right),-.5f,.5f);
        float refined=c+.25f*(right-left)*sub;
        if (refined>peak) {
            runner=peak; peak=refined; best=d; shift=float(d)-float(radius)+sub;
        } else runner=max(runner,refined);
    }
    float other=max(runner,max(r[0],r[shifts-1]));
    float z=coverage[best];
    float margin=peak-other;
    float reliable=smoothstep(.24f,.46f,z)*smoothstep(.52f,.73f,peak)
                 *smoothstep(.012f,.045f,margin);
    // A band requires a clear correlation peak and support from several tiles.
    if (band) reliable=smoothstep(.40f,.72f,z)*smoothstep(.64f,.86f,peak)
                       *smoothstep(.020f,.065f,margin);
    if (abs(shift)>19.5f) reliable=0;
    if (band || reliable<.002f) {
        dst[uint2(axis,band)]=reliable<.002f ? (float4)0 : float4(shift,reliable,0,0);
        return;
    }
    // Fit the displacement normal to the line as an affine function of
    // screen position. The local peak may move at most two pixels away.
    float3 a=0,b=0,h=0, rhs=0;
    for (uint i=0;i<tileCount;++i) {
        uint row=axis*tileCount+i;
        uint j=best;
        float high=-2;
        for (int u=max(1,int(best)-2);u<=min(shifts-2,int(best)+2);++u) {
            float dist=float(u)-float(radius)-shift;
            float v=vectors[uint2(u,row)].x-.030f*dist*dist;
            if (v>high) {j=uint(u);high=v;}
        }
        float3 e=vectors[uint2(j,row)].xyz;
        float l=vectors[uint2(j-1,row)].x, r1=vectors[uint2(j+1,row)].x;
        float v=float(j)-float(radius)+clamp(.5f*(r1-l)/max(.005f,2*e.x-l-r1),-.5f,.5f);
        float wt=e.y*smoothstep(.55f,.85f,e.x)*(1-smoothstep(1.3f,2.3f,abs(v-shift)));
        float3 p=float3(1.f,(float2(i%tilesX,i/tilesX)+.5f)/float2(tilesX,tilesY)-.5f);
        a+=wt*p;b+=wt*p.y*p;h+=wt*p.z*p;
        rhs+=wt*(v-shift)*p;
    }
    a.x+=1.5f;b.y+=.21f;h.z+=.21f;
    float det=dot(a,cross(b,h));
    float3 fit=float3(dot(rhs,cross(b,h)),dot(rhs,cross(h,a)),dot(rhs,cross(a,b)))/max(det,.00001f);
    fit=clamp(fit,-float3(.75f,3.f,3.f),float3(.75f,3.f,3.f));
    reliable*=smoothstep(5.f,13.f,a.x);
    dst[uint2(axis,0)]=float4(shift+fit.x,reliable,fit.yz);
}
float2 channel(float2 pair, bool reverse) {return reverse ? pair.yx : pair;}
inline float2 lineCorrection(float2 p, float2 prior,
                             float4 sx, float4 sy, bool reverse) {
    bool horizontal=sy.y>sx.y;
    float4 match=horizontal?sy:sx;
    const float2 n=horizontal?float2(0,1):float2(1,0), t=n.yx;
    float delta=match.x+dot(match.zw,p/float2(imageSize)-.5f);
    const float shift=reverse?-delta:delta;

    float2 result=prior;
    [branch] if (abs(shift-dot(prior,n))>=1.5f) {
        float2 target=shift*n+t*clamp(dot(prior,t),-4.f,4.f);
        float2 energy=0;
        const float minEnergy=.003f;
        float e0=0,e1=0, ea=0,eb=0,ab=0;
        [unroll] for(int i=-2;i<=2;++i) {
            float2 x=p+float(i)*2.f*n;
            float2 sa=readLuma(x+n)-readLuma(x-n);
            float2 ta=readLuma(x+t)-readLuma(x-t);
            float a=channel(sa,reverse).x, at=channel(ta,reverse).x;
            float2 y=x+target, z=x+prior;
            float b=channel(readLuma(y+n)-readLuma(y-n),reverse).y;
            float c=channel(readLuma(z+n)-readLuma(z-n),reverse).y;
            e0+=(a-c)*(a-c);e1+=(a-b)*(a-b);
            ea+=a*a;eb+=b*b;ab+=a*b;
            energy+=float2(a*a,at*at);
        }

        e0*=3; e1*=3; ea*=3; eb*=3; ab*=3; energy*=3;
        float anisotropy=smoothstep(.55f,1.85f,energy.x/max(minEnergy,energy.y));
        float corr=ab*rsqrt(max(ea*eb,1e-7f));
        float better=smoothstep(.04f,.38f,(e0-e1)/max(minEnergy,e0));
        // Similar costs can occur when a local vector locks on to an adjacent
        // identical slat. Trust a supported long profile only on strong lines.
        float edge=smoothstep(.0025f,.016f,min(ea,eb));
        float matchQuality=smoothstep(.03f,.56f,corr);
        float gain=match.y*anisotropy*edge*matchQuality*lerp(.92f,1.f,better);
        result=lerp(prior,target,gain);
    }
    return result;
}

[numthreads(8,8,1)]
void correctLines(uint2 gid : SV_DispatchThreadID) {
    if (any(gid >= (imageSize+3)/4)) return;
    float4 c=vectors[gid];
    float2 p=min(float2(gid)*4+2.f,float2(imageSize)-.5f);
    float4 sx=lines[uint2(0,0)],sy=lines[uint2(1,0)];
    // Do not replace an established global match on the other axis.
    if (max(sx.y,sy.y)<=.006f) {
        uint2 band=uint2(p*float2(tilesX,tilesY)/float2(imageSize))+1;
        sx=lines[uint2(0,band.y)];
        sy=lines[uint2(1,band.x)];
    }
    [branch] if (c.x<16384.f && max(sx.y,sy.y)>.006f) {
        c.xy=lineCorrection(p,c.xy,sx,sy,false);
        c.zw=lineCorrection(p,c.zw,sx,sy,true);
    }
    dst[gid]=c;
}
