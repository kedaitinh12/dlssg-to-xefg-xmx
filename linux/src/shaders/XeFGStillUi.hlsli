// Where the two real frames have interface that stays in its place while the scene behind it moves (XeFGStillUi.hlsl), for the
// blend (SharpBlend.hlsl's STILL). A bit for each quad of the output, 1: interface or right next to some. Two words for each cell
// of 16x16 pixels
//
// The shader declares size before it

RWByteAddressBuffer still : register(u2);

// A cell's third word has a bit for each of its 4x4 cells of 4x4 pixels: something is known of a panel there (XeFGPanels.hlsl).
// Behind those cells' own planes (XeFGStillUi.hlsl) a word for each such cell. An interface that the scene shows through is
// through * scene + color there. Bit 31: it holds for this pair. Without it, or without a through: something is there that isn't
// known, and what is around isn't taken off for it
uint PanelsAt() { return ((size.x + 15) >> 4) * ((size.y + 15) >> 4) * 20; }

static const uint Interface = 1, Outside = 2; // or 0, the scene

// What is at a place, two lookups in one: x as StillAt had it, y the panel's word, 0 nearly everywhere
uint2 PlaceAt(float2 position)
{
	if (any(position < 0.0) || any(position >= float2(size)))
		return uint2(Outside, 0);

	const uint2 pixel = uint2(position), quad = pixel >> 1, small = pixel >> 2;
	const uint3 words = still.Load3((((size.x + 15) >> 4) * (pixel.y >> 4) + (pixel.x >> 4)) << 4);
	uint2 place = uint2((quad.y & 4 ? words.y : words.x) >> ((quad.y & 3) * 8 + (quad.x & 7)) & 1, 0);
	[branch] if (words.z >> ((small.y & 3) * 4 + (small.x & 3)) & 1)
		place.y = still.Load((PanelsAt() + ((size.x + 3) >> 2) * small.y + small.x) << 2);
	return place;
}

float Through(uint panel) { return (float(panel >> 24 & 127) - 1.0) / 126.0; }
float3 Color(uint panel) { return float3(uint3(panel, panel >> 8, panel >> 16) & 255) / 255.0; }
// It is one that can be taken off: at least a quarter of the scene shows through, and it holds
bool On(uint panel) { return panel >> 31 && (panel >> 24 & 127) != 0; }
bool Unsure(uint panel) { return panel != 0 && !On(panel) && (panel >> 31 || (panel >> 24 & 127) >= 33); }

// What is behind a panel
float3 Behind(uint panel, float3 shown)
{
	[branch] if (On(panel))
		shown = saturate((shown - Color(panel)) / Through(panel));
	return shown;
}

// Whether a place is no source for a warp. A panel can be taken off, but a warp that has none is better, and hardly anything shows
// through the ones that are neither on nor unsure
uint Blocked(uint2 place) { return place.y != 0 && !Unsure(place.y) ? Interface : place.x; }

// How far a pixel is something that the panel can't be with any scene behind it, as a needle or a road on a map
float Foreign(uint panel, float3 shown)
{
	const float3 over = max(Color(panel) - shown, shown - Color(panel) - Through(panel));
	return smoothstep(0.02, 0.08, max(max(over.x, over.y), over.z));
}

// Which of a pair of warps to go by, from what is at their places in the previous frame and in the next: interface doesn't belong
// in the scene that moves. The share of the previous one, or Both: as the network has it, also where neither is of use
static const int Both = -1;

int Take(uint atPrevious, uint atNext)
{
	return atPrevious + atNext == Interface ? atPrevious == 0 : Both;
}

// How far a pixel is interface that is held: the same in both frames. strength: the tab's, 1 is 100%
float Held(float3 a, float3 b, float strength)
{
	const float3 differs = abs(a - b);
	const float most = max(max(differs.x, differs.y), differs.z) / max(strength, 1.0);
	return min(strength, 1.0) * (1.0 - smoothstep(6.0 / 255.0, 16.0 / 255.0, most));
}

// The overlay's colors: held, marked but as XeFG interpolates it, and the scene that a copy of the interface was kept out of
static const float3 HeldColor = float3(0.0, 0.6, 0.1), MarkedColor = float3(0.6, 0.5, 0.0), SparedColor = float3(0.0, 0.25, 0.6),
	PanelColor = float3(0.5, 0.0, 0.6); // a panel that was taken off and put back
