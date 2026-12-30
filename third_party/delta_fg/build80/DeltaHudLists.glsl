// "Cleaner UI": the tiles of 16 x 16 pixels that each pass goes through, so that none does anything where there's nothing for it. A list
// for each: the compositions of a generated frame, without interface, by the mask, by the layer, and with what the game
// draws in both images, next to interface or without any, and for the tiles without interface that read from ones with it, which takes
// about half of what the ones with it do (DeltaHudTiles.comp), and DeltaHudLayer.comp, once per pair (DeltaHudNear.comp). The includer declares pc with limit, the output's size, and Lists: a buffer of
// uints with, for each list, what an indirect dispatch takes, as rows of groups since there can be more than 65535 tiles, and how many
// tiles it has. The dll leaves them at Row, 0, 1, 0 before they are written. Then the tiles of each list in turn, x | y << 16, and last a
// uint for every tile: the stamp of the last pair whose mask (DeltaHud.comp) had anything in it, and two rows more that nobody writes. Then
// what DeltaHudBare.comp counts: the tiles that change and differ, the pairs, the tiles that change, the ones that
// DeltaHudTiles.comp finds to go with the scene, and the first and third of
// them for the last two pairs, that take turns by the first of pc's words, which no other of Cleaner UI's passes reads. And the tiles whose
// interface moves, for the last two pairs too, since ever the ones that are as the frame before in the image, and as the one after, and
// whether the older frame's image was of no use in the pair before, where it was the newer one's. After that, whose turn it is, BarePair, for
// who doesn't have it, and the images without interface as a color for each tile, its mean: the two of the pair by turns, and what there would
// be in between of them (DeltaHudTiles.comp). Then how much of the scene shows through, three uints for each tile,
// twice. And last the stamp of the last pair that had something that only an interface can be (DeltaHud.comp), or 0: anywhere, and near each
// square of 4 x 4 tiles
const uint PlainTiles = 0u, MaskTiles = 1u, LayerTiles = 2u, TrialTiles = 3u, DrawnTiles = 4u, MarkTiles = 5u, ReadTiles = 6u, ListsAll = 7u;
const uint Row = 64u, Header = 4u * ListsAll;
const uint Seen = 512u, Held = 256u; // with a tile's stamp: interface over what moves, and remembered over what doesn't
// With a tile. Hold: in TrialTiles, that nothing of it changes, and in LayerTiles, that a light goes over it. Moves: that the interface
// itself moves there, as a map that scrolls. In the composition with BARE, Hold: that only one of the two frames has interface
// there, and Moves: that what changes stays where it is, and doesn't go with the scene (DeltaHudTiles.comp).
// In ReadTiles, Hold: that not all of the tile was looked at.
// Blurs: that the interface doesn't let through any of the scene's detail (DeltaHudBare.comp)
const uint Hold = 0x80000000u, Moves = 0x8000u, Blurs = 0x4000u;
#define BarePair (pc.unused[0].x) // 0 or 2
#define BareSways ((pc.unused[0].y & 1u) != 0u) // whether DeltaHudSway.comp goes after DeltaHudBare.comp: TrialTiles are for it
#define BareCounts ((pc.unused[0].y & 2u) != 0u) // the first generated frame of the pair: DeltaHudTiles.comp counts what goes with the scene
#define BareKnown ((pc.unused[0].y & 4u) != 0u) // the image is known to be of use (DeltaMap::BareWatch)
#define SwayingAt (tileAt(ListsAll + 1u, 2u * tilesOf().x) + 8u + BarePair / 2u)
#define BareWasOff (tileAt(ListsAll + 1u, 2u * tilesOf().x) + 12u)
#define BareTurn (tileAt(ListsAll + 1u, 2u * tilesOf().x) + 13u)
#define BareFits(pair) (lists[pair] * 10u <= lists[(pair) + 1u] * 6u) // most of what moved in a pair is as in its image, by its two counts
uvec2 tilesOf() { return (pc.limit.xy + 15u) / 16u; }
const float Drawn = 0.3; // in the tiles' image, for one with some of what the game draws in both
const float Unlooked = 0.02; // and without anything in the part of it that was looked at
uint tileAt(uint list, uint place) { const uvec2 all = tilesOf(); return Header + all.x * all.y * list + place; }
uint meanAt(uint which, ivec2 tile) { const ivec2 all = ivec2(tilesOf()); tile = clamp(tile, ivec2(0), all - 1); return BareTurn + 1u + uint((int(which) * all.y + tile.y) * all.x + tile.x); }
// How much of what changes in the scene shows through the interface of each tile, for the two pairs by turns (DeltaHudBare.comp). Of its
// detail: how much changes, and how much of that does so in the shown image. And of the rest, with how much changes in the shown image.
// pairs: in how many of them it did
struct Through { vec2 detail; vec3 coarse; float pairs; };
uint throughAt(uint which, ivec2 tile) { const ivec2 all = ivec2(tilesOf()); tile = clamp(tile, ivec2(0), all - 1); return BareTurn + 1u + uint(((3 + 3 * int(which)) * all.y + 3 * tile.y) * all.x + 3 * tile.x); }
uvec3 packThrough(Through t) { return uvec3(packHalf2x16(t.detail), packHalf2x16(t.coarse.xy), packHalf2x16(vec2(t.coarse.z, t.pairs))); }
Through throughOf(uvec3 t) { const vec2 last = unpackHalf2x16(t.z); return Through(unpackHalf2x16(t.x), vec3(unpackHalf2x16(t.y), last.x), last.y); }
ivec2 squaresOf() { return ivec2((tilesOf() + 3u) / 4u); }
#define ProvenAny throughAt(2u, ivec2(0))
uint provenAt(ivec2 square) { const ivec2 all = squaresOf(); square = clamp(square, ivec2(0), all - 1); return ProvenAny + 1u + uint(square.y * all.x + square.x); }
// What the game draws in both images and stays where it is while the scene moves, as the lines of a scope: neither tells it from the scene. How
// sure it is in each of the 16 squares of 4 x 4 pixels of a tile, two bits for each, and at 3 it is (DeltaHudDrawn.comp)
uint drawnAt(ivec2 tile) { const ivec2 all = squaresOf(); return ProvenAny + 1u + uint(all.x * all.y + tile.y * int(tilesOf().x) + tile.x); }
// In how many tiles it was, for the last two pairs by turns, after all of those. In a few it's by chance, and nothing goes by it. While one of
// them is counted there's the other's, and what goes by them takes the most
uint drawnCountAt(uint which) { return drawnAt(ivec2(0, int(tilesOf().y))) + which; }
// And of those tiles, over a scene that moves, how many there were and how many still had something that stays, by the same turns: once it's gone
// from the screen, most of them have nothing. Then how much speaks for each of the squares, four bits for each, two uints for each tile
uint drawnSeenAt(uint which) { return drawnCountAt(2u) + which; }
uint drawnStaysAt(uint which) { return drawnCountAt(4u) + which; }
uint drawnProofAt(ivec2 tile) { return drawnCountAt(6u) + 2u * uint(tile.y * int(tilesOf().x) + tile.x); }
// And of a tile that has some, how opaque what stays is in each pixel, as it changes that much less than what is around: eight bits for each,
// 64 uints for each tile, and before them in how many pairs it was looked at
uint pairsAt(ivec2 tile) { return drawnCountAt(6u) + 2u * tilesOf().x * tilesOf().y + 65u * uint(tile.y * int(tilesOf().x) + tile.x); }
uint pixelsAt(ivec2 pixel) { return pairsAt(pixel >> 4) + 1u + uint((pixel.y & 15) * 4 + (pixel.x >> 2 & 3)); }
// After those, a uint for each row of 16 pixels of each tile, by which the compositions go: in both halves the ones that have some, in the upper
// one alone the ones next to them, as their rim is too faint to be known, and in the lower one alone what isn't known yet (DeltaHudDrawn.comp)
uint rowsAt(ivec2 pixel) { const ivec2 all = ivec2(tilesOf()), tile = pixel >> 4; return drawnCountAt(6u) + 67u * uint(all.x * all.y) + 16u * uint(tile.y * all.x + tile.x) + uint(pixel.y & 15); }
// Then in how many tiles without any there was some to be seen, of the few that are looked at by turns: by the same turns. And how many pairs ago
// all of the tiles were looked at because of that, up to 255
uint drawnNewAt(uint which) { return drawnCountAt(6u) + 83u * tilesOf().x * tilesOf().y + which; }
// And how many of the drawnCountAt ones have a line that is there without a doubt, by the same turns
uint drawnClearAt(uint which) { return drawnNewAt(3u) + which; }
uint pixelOf(ivec2 pixel) { return lists[pixelsAt(pixel)] >> uint(pixel.x & 3) * 8u & 255u; }
#define manyDrawn() (max(lists[drawnCountAt(0u)], lists[drawnCountAt(1u)]) * 300u >= tilesOf().x * tilesOf().y)
bool isDrawn(uint squares) { return (squares & squares >> 1u & 0x55555555u) != 0u; } // any of them at 3
// Whether any square has some from one place to another, in pixels: it's sure there, or almost, next to a sure one of its tile
bool drawnIn(vec2 from, vec2 to)
{
    const ivec2 all = ivec2(pc.limit.xy) - 1, lo = clamp(ivec2(floor(from)), ivec2(0), all) >> 2, hi = clamp(ivec2(floor(to)), ivec2(0), all) >> 2;
    for (int y = lo.y >> 2; y <= hi.y >> 2; y++) for (int x = lo.x >> 2; x <= hi.x >> 2; x++)
    {
        const uvec2 a = uvec2(max(lo - ivec2(x, y) * 4, ivec2(0))), b = uvec2(3 - min(hi - ivec2(x, y) * 4, ivec2(3)));
        const uint squares = lists[drawnAt(ivec2(x, y))], row = 0xAAu >> b.x * 2u & 0xAAu << a.x * 2u; // of each square, the bit of 2 and of 3
        if ((squares & row * 0x01010101u & 0xFFFFFFFFu >> b.y * 8u & 0xFFFFFFFFu << a.y * 8u) != 0u && isDrawn(squares)) return true;
    }
    return false;
}
// Whether one of those is recent. known: there was a pair before
const uint Proven = 120u;
bool isProven(uint had, uint stamp, bool known) { return had != 0u && had < 256u && (had == stamp || known && (stamp + 255u - had) % 255u < Proven); }
uint packMean(vec3 color) { const uvec3 c = uvec3(clamp(color, 0.0, 1.0) * 1023.0 + 0.5); return c.x | c.y << 10u | c.z << 20u; }
vec3 meanOf(uint mean) { return vec3(mean & 0x3FFu, mean >> 10u & 0x3FFu, mean >> 20u) / 1023.0; }
// The image blurred as much as a tile is wide, at a place in pixels
#define BLURRED(which, at) blurredOf(which, (at) / 16.0 - 0.5)
#define DECLARE_BLURRED vec3 blurredOf(uint which, vec2 p) \
{ \
    const ivec2 tile = ivec2(floor(p)); const vec2 f = p - floor(p); \
    const uint a = lists[meanAt(which, tile)], b = lists[meanAt(which, tile + ivec2(1, 0))], c = lists[meanAt(which, tile + ivec2(0, 1))], d = lists[meanAt(which, tile + 1)]; \
    return mix(mix(meanOf(a), meanOf(b), f.x), mix(meanOf(c), meanOf(d), f.x), f.y); \
}
uint stampAt(ivec2 tile) { return uint(int(tileAt(ListsAll, 0u)) + tile.y * int(tilesOf().x) + tile.x); }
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
bool takeTile(uint list, out uvec2 tile, out bool hold, out bool moves, out bool blurs)
{
    hold = false; moves = false; blurs = false;
    const uint place = gl_WorkGroupID.y * Row + gl_WorkGroupID.x;
    tile = uvec2(0u);
    if (place >= lists[list * 4u + 3u]) return false;
    const uint both = lists[tileAt(list, place)];
    tile = uvec2(both, both >> 16u) & 0x3FFFu; hold = (both & Hold) != 0u; moves = (both & Moves) != 0u; blurs = (both & Blurs) != 0u;
    return true;
}
bool takeTile(uint list, out uvec2 tile, out bool hold) { bool moves, blurs; return takeTile(list, tile, hold, moves, blurs); }
bool takeTile(uint list, out uvec2 tile) { bool hold; return takeTile(list, tile, hold); }
#endif
