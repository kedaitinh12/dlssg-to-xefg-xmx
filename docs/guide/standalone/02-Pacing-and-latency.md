# Pacing and latency

Frame generation has to wait for the next picture, so it adds about half of one of the game's pictures of delay. These keep it small and the frames even.

- **Keep to what the display can show** (`LimitToDisplay`, on): slows the game down a little, so that no frame is lost. Without it, frames over the display's rate make the motion uneven.
- **Keep the game from working ahead** (`LowLatency`): where the graphics card holds the game up, its pictures wait in line, and what you did with them. Less delay, hardly any fewer
  frames. Games with Reflex, Anti-Lag 2 or XeLL do better with those.
- **One more picture on its way while the game is held back** (`OneMorePicture`, on): for games that wait until the display has taken their last picture. Without it they fall below
  the limit and move unevenly. Other games aren't touched.
- **Slow the game down before a picture, not after it** (`LimitAtStart`): a limited game waits before it reads your input. In made-up games the delay went from 25 to 11 ms.
- **Even out the game's pictures** (`EvenPictures`): for games that take short and long in turn.
- **Give a full graphics card some room** (`EaseOff`): for games that stutter because the card works all the time. Up to 15 % fewer pictures.
- **Show the frames at the game's own pace** (`PaceByGame`): experimental. Compare a slow turn of the camera with and without it.
- **Get every frame ready before its moment** (`CopyAhead`, on). Turn it off if the frames come less evenly with it.
- **V-Sync** (`VSync`): only without a variable refresh rate. More delay.
- **Tell Radeon Anti-Lag about the frames** (`AntiLagNotice`): if the picture stops again and again at 4x with Anti-Lag on. Turning Anti-Lag off is the other way.

## Too much for the card?

The menu and a line on the screen say when the graphics card can't make the frames in time. Then: fewer frames (*How many*), lower settings in the game, or **Max Performance**.

Guide 05 takes the delay out of looking around altogether.
