// "Cleaner UI": the tiles of 16 x 16 pixels that each pass goes through, so that none does anything where there's nothing for it. A list
// for each: the compositions of a generated frame, without interface, by the mask and by the layer (DeltaHudTiles.comp), and
// DeltaHudLayer.comp, once per pair (DeltaHudNear.comp). The includer declares pc with limit, the output's size, and Lists: a buffer of
// uints with, for each list, what an indirect dispatch takes, as rows of groups since there can be more than 65535 tiles, and how many
// tiles it has. The dll leaves them at Row, 0, 1, 0 before they are written. Then the tiles of each list in turn, x | y << 16, and last a
// uint for every tile: the stamp of the last pair whose mask (DeltaHud.comp) had anything in it, and two rows more that nobody writes. Then
// what DeltaHudBare.comp counts: the tiles that change and differ, the pairs, the tiles that change, the ones that
// DeltaHudTiles.comp finds to go with the scene, and the first and third of
// them for the last two pairs, that take turns by the first of pc's words, which no other of Cleaner UI's passes reads. And the tiles whose
// interface moves, for the last two pairs too, since ever the ones that are as the frame before in the image, and as the one after, and
// whether the older frame's image was of no use in the pair before, where it was the newer one's
const uint PlainTiles = 0u, MaskTiles = 1u, LayerTiles = 2u, TrialTiles = 3u;
const uint Row = 64u, Header = 16u;
const uint Seen = 512u, Held = 256u; // with a tile's stamp: interface over what moves, and remembered over what doesn't
// With a tile. Hold: in TrialTiles, that nothing of it changes, and in LayerTiles, that a light goes over it. Moves: that the interface
// itself moves there, as a map that scrolls
const uint Hold = 0x80000000u, Moves = 0x8000u;
#define BarePair (pc.unused[0].x) // 0 or 2
#define BareSways ((pc.unused[0].y & 1u) != 0u) // whether DeltaHudSway.comp goes after DeltaHudBare.comp: TrialTiles are for it
#define BareCounts ((pc.unused[0].y & 2u) != 0u) // the first generated frame of the pair: DeltaHudTiles.comp counts what goes with the scene
#define BareKnown ((pc.unused[0].y & 4u) != 0u) // the image is known to be of use (DeltaMap::BareWatch)
#define SwayingAt (tileAt(5u, 2u * tilesOf().x) + 8u + BarePair / 2u)
#define BareWasOff (tileAt(5u, 2u * tilesOf().x) + 12u)
#define BareFits(pair) (lists[pair] * 10u <= lists[(pair) + 1u] * 6u) // most of what moved in a pair is as in its image, by its two counts
uvec2 tilesOf() { return (pc.limit.xy + 15u) / 16u; }
uint tileAt(uint list, uint place) { const uvec2 all = tilesOf(); return Header + all.x * all.y * list + place; }
uint stampAt(ivec2 tile) { return uint(int(tileAt(4u, 0u)) + tile.y * int(tilesOf().x) + tile.x); }
#ifdef WRITES
void addTile(uint list, uvec2 tile, uint flags)
{
    const uint place = atomicAdd(lists[list * 4u + 3u], 1u);
    lists[tileAt(list, place)] = tile.x | tile.y << 16u | flags;
    if (place % Row == 0u) atomicMax(lists[list * 4u + 1u], place / Row + 1u);
}
void addTile(uint list, uvec2 tile) { addTile(list, tile, 0u); }
#else
// The tile of this group, false if it has none
bool takeTile(uint list, out uvec2 tile, out bool hold, out bool moves)
{
    hold = false; moves = false;
    const uint place = gl_WorkGroupID.y * Row + gl_WorkGroupID.x;
    tile = uvec2(0u);
    if (place >= lists[list * 4u + 3u]) return false;
    const uint both = lists[tileAt(list, place)];
    tile = uvec2(both, both >> 16u) & 0x7FFFu; hold = (both & Hold) != 0u; moves = (both & Moves) != 0u;
    return true;
}
bool takeTile(uint list, out uvec2 tile, out bool hold) { bool moves; return takeTile(list, tile, hold, moves); }
bool takeTile(uint list, out uvec2 tile) { bool hold; return takeTile(list, tile, hold); }
#endif
