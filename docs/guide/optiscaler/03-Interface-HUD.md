# The game's interface (HUD)

Generated frames lie between two of the game's pictures. What moves with the scene behind it, like a health bar in front of a landscape, would be dragged along. This part of the mod
keeps the interface where it is.

- **HUDless UI**, on: if the game hands over a picture without its interface, that one is used. Best result, hardly any cost.
- **HUD protection tier**:
  - *Auto (3-Tier)*: start with this. It takes Tier 4 where that can run, else Tier 1 or 3.
  - *Tier 1*: only what the game hands over.
  - *Tier 2*: finds the interface by comparing the two pictures of the game. If Tier 1 flickers.
  - *Tier 3 (Hybrid)*: matches the colors of the two pictures (HDR, interfaces that change) and keeps what stands still.
  - *Tier 4 (Cleaner UI)*: separates the interface from the scene where the frame is put together. Turns on *Warp colors in composition* by itself.
  - *Off*: fastest. Letters can waver.
- **Allow Tier 4 in Auto**, on.
- **Sharper edge**, on: no softer, specked frames near the screen's edges in fast scenes.

## For games without a picture that lacks the interface

- **HUD by the frame's alpha**: many Unreal games leave in the picture's alpha how much of each pixel the interface covers. The mod looks whether that is right before it uses it.
- **Find the picture without HUD (experimental)**: looks for that picture in what the game draws: what was there before the interface went over it, or a picture that the
  game finished just before. Turn it on, restart the game and move around for some seconds. Once the menu says *[found: ...]*, it's used as if the game had given it. If it
  says that none was found, nothing is changed. Copies one picture more for each of the game's frames. Not with OptiScaler's *FG Output = XeFG* yet.
- **HUD panels that slide**: a menu panel that slides in is torn in generated frames otherwise. Costs time, so no button turns it on.
- **UI / HUDless transition guard**: no frames for a moment when a menu opens. Only if the screen flashes then.

## For games with one

- **HUD alpha blending**: what is behind a translucent panel moves in all frames.
- **Film grain isn't HUD**, on: where the game adds film grain or dithering after that picture, Tier 2 and 3 would take the dots for interface, and Cleaner UI couldn't
  use the picture. The grain moves with the scene then. Without a grain nothing changes. Turn it off if parts of the interface get see-through.
- **UI alpha mode** and **Tone-Map Matcher**: leave them at *Auto*. Change them if the interface has wrong colors or dark rims.

## Something is wrong?

- Turn on **Color what Cleaner UI takes for interface** under *Diagnostics*: what turns green is taken for interface. If half of the scene is green, choose *Tier 1* or *Tier 3*.
- Parts of the interface get torn beside something that moves: turn off *GhostBuster* (guide 04).
- **Hide HUD-less (diagnostic)**: the mod goes on as if the game gave no such picture. If that is better, the game's is wrong: leave it on and report the game.
