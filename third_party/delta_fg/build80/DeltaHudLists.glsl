// "Cleaner UI": the tiles of 16 x 16 pixels that each pass goes through, so that none does anything where there's nothing for it. A list
// for each: the compositions of a generated frame, without interface, by the mask and by the layer (DeltaHudTiles.comp), and
// DeltaHudLayer.comp, once per pair (DeltaHudNear.comp). The includer declares pc with limit, the output's size, and Lists: a buffer of
// uints with, for each list, what an indirect dispatch takes, as rows of groups since there can be more than 65535 tiles, and how many
// tiles it has. The dll leaves them at Row, 0, 1, 0 before they are written. Then the tiles of each list in turn, x | y << 16, and last a
// uint for every tile: the stamp of the last pair whose mask (DeltaHud.comp) had anything in it, and two rows more that nobody writes
const uint PlainTiles = 0u, MaskTiles = 1u, LayerTiles = 2u, TrialTiles = 3u;
const uint Row = 64u, Header = 16u;
const uint Seen = 512u, Held = 256u; // with a tile's stamp: interface over what moves, and remembered over what doesn't
// With a tile. Hold: in TrialTiles, that nothing of it changes, and in LayerTiles, that a light goes over it. Moves: that the interface
// itself moves there, as a map that scrolls
const uint Hold = 0x80000000u, Moves = 0x8000u;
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
