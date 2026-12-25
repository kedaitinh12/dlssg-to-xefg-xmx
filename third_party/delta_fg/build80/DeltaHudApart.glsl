// "Cleaner UI" where the game gives an image without the interface: whether a pixel of the shown one isn't as in it, and so has interface.
// Not for what only the rounding makes differ, nor for the blackest, since the screen's black may be put in after that image is taken
bool apart(vec3 shown, vec3 bare)
{
    const float Black = 0.012;
    const vec3 differs = abs(max(shown, Black) - max(bare, Black));
    return max(max(differs.x, differs.y), differs.z) > 0.004;
}
// Whether both shown images may have the same interface, where only one of them isn't as the scene behind it: what it lets through of the scene
// can be any part, and where the scene is of its color it can't be told, as a dark panel over what is black
bool sameOver(vec3 shown, vec3 behind, vec3 shownOlder, vec3 behindOlder)
{
    const vec3 changes = behind - behindOlder;
    const float k = clamp((0.0004 + dot(shown - shownOlder, changes)) / (0.0004 + dot(changes, changes)), 0.0, 1.0);
    const vec3 off = abs(shown - shownOlder - k * changes);
    return max(max(off.x, off.y), off.z) < 0.03;
}
