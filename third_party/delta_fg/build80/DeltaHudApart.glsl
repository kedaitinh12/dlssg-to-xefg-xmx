// "Cleaner UI" where the game gives an image without the interface: whether a pixel of the shown one isn't as in it, and so has interface.
// Not for what only the rounding makes differ, nor for the blackest, since the screen's black may be put in after that image is taken
bool apart(vec3 shown, vec3 bare)
{
    const float Black = 0.012;
    const vec3 differs = abs(max(shown, Black) - max(bare, Black));
    return max(max(differs.x, differs.y), differs.z) > 0.004;
}
