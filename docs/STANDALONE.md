# XeMFG standalone

Frame generation with XeFG in games that have none, without OptiScaler. It takes the finished picture where the game shows it, estimates the
motion between two pictures, and shows the frames between them on a surface over the game's window, at even times.

**State:** first version. It has run on Microsoft's software renderer with a small test program only. It has not been run on a real graphics
card or in a real game yet. Keep a copy of your saves and don't use it online.

## What it needs

- Windows 10 2004 or later, a graphics card with Direct3D 12
- `libxess_fg.dll` 1.3.1 or later from Intel's XeSS SDK 3.0.2 or later (OptiScaler's package has one, too). Without it, or on a graphics card that XeFG
  doesn't run on, Frayxel makes the frames instead (`Generator`, below)
- An ASI loader, for example [Ultimate ASI Loader](https://github.com/ThirteenAG/Ultimate-ASI-Loader): 64-bit for a 64-bit game, 32-bit for a
  32-bit one
- A game **without anti-cheat**. It stays off where it finds one

| API | How the picture gets to XeFG |
| --- | --- |
| Direct3D 11, 12 | copied on the graphics card |
| Direct3D 10 | copied on the graphics card |
| Direct3D 9 | on the graphics card for Direct3D 9Ex games, through system memory for the others (costs some time per picture) |
| OpenGL | on the graphics card with WGL_NV_DX_interop2, else through system memory |
| Vulkan | copied on the graphics card. The driver needs VK_KHR_external_memory_win32 |

Direct3D 8 and older need a wrapper to a newer API (d3d8to9, dgVoodoo 2). DXVK games count as Vulkan.

## Install

Everything goes next to the game's `.exe` (in Unreal games that is the one in `Binaries\Win64`):

1. The ASI loader, under a name that the game loads (`dinput8.dll`, `version.dll`, `winmm.dll` ...).
2. From this package's `standalone` folder: `XeMFG-Standalone.ini`, and
   - 64-bit game: `XeMFG-Standalone64.asi`, and `XeMFG-Host.exe` for Frame Warp
   - 32-bit game: `XeMFG-Standalone32.asi` and `XeMFG-Host.exe`
3. This package's folder `custom` with what is in it.
4. `libxess_fg.dll`.

Do not install it beside OptiScaler for the same game: OptiScaler does the frame generation there with the same dll, and the standalone turns
itself off.

## From outside the game

For games that a dll can't be put beside, or that don't take one. Nothing is loaded into the game and nothing in it is hooked: Windows gives the
picture of its window, and the frames are shown on a window of XeMFG's own that lies over the game's.

1. Put `XeMFG-Host.exe`, `XeMFG-Standalone.ini`, the folder `custom` and `libxess_fg.dll` into any folder, not the game's.
2. Start `XeMFG-Host.exe`. Its icon is beside the clock, with **Quit**.
3. Start the game, **borderless or windowed**, and press **Ctrl+Alt+G** in it (`OutsideKey`). The same key turns it off for this window.

**End** and **Insert** are the same as in the game. While the menu is open the game doesn't have the keyboard, and many pause.

- It needs Windows 10 2004 or later. Windows 10 draws a yellow edge around the window, Windows 11 doesn't.
- There is more delay than with the dll in the game: the picture comes when Windows has composed it.
- The game can't be slowed down from there. Limit it in the game to half the display's rate for 2x, a third for 3x. When it shows much more than the
  display has room for, only every second or third picture is taken.
- `SceneData`, `SuperResolution`, `LowLatency`, `OneMorePicture`, `EaseOff`, `LimitAtStart` and `EvenPictures` need the dll in the game. HDR works when it is on in Windows.
- It works for 32 and 64-bit games of any API. A game that runs as administrator needs `XeMFG-Host.exe` started as administrator, too.
- Whether an online game's anti-cheat minds a window over it is up to that game. Nobody has asked them: don't use it there.

## Use

- While the menu is open the game gets no input: no messages, and nothing from `GetAsyncKeyState`, `GetKeyState`, `GetKeyboardState`, `GetRawInputBuffer`, XInput, or the keyboard and the mouse
  of DirectInput 8 (`src/standalone/front/HeldInput.h`). What a game reads from the device itself (a PlayStation gamepad without Steam Input, GameInput) still reaches it. A gamepad works in the
  menu (`src/standalone/MenuPad.h`), and with `MenuPad=1` both sticks, pressed for a second, open it. With a real gamepad nobody has tried it yet.
- **End** turns generated frames on and off. **Insert** opens the menu: how many frames, limit to the display, upscaling, and the same settings
  as this mod's tab in OptiScaler.
- **Language** at the top of the menu (`Language=vi` under `[XeMFG XMX]`) shows it in Vietnamese, or in another language that has a file in the folder
  `languages` beside the mod's dll. What the file doesn't have stays in English. `README.txt` there says how to add a language or mend a translation.
- Play in **borderless or windowed** mode. Exclusive fullscreen of Direct3D games is turned into a borderless window (`Borderless=1`), choose
  the desktop's resolution in the game then.
- With `Upscale=1` a game that runs at a lower resolution than its window is scaled up, with FSR 1 or MAKO (`Scaler=1`).
- `Multiplier=0` picks the number of frames by itself: as many as the display can show, fewer when the graphics card can't keep up.
- Three buttons at the top of the menu's own tab set everything at once, in the mod's tab too: **Default Settings**, **Max Performance** and **Quality**.
  A line below says how many settings changed and how many of them wait for the next start of the game, and **Undo** puts back what was there. They are
  kept when the menu is closed. Your keys stay. Quality also turns on the game's own depth and motion, which hooks the game's drawing from the next start
  on: if the game crashes while it starts, it starts without that the next time.
- `Generator=1` (in the menu: **Made by**) has Frayxel make the frames instead of XeFG. It searches the two pictures for the motion and blends them along
  it, without a network, so it runs on every graphics card and needs no `libxess_fg.dll`. It searches once for all frames of a pair, and where the scene
  is cut it shows the nearer picture instead of a blend. Things that move in front of others have rougher edges than with XeFG, and `FindInterface` does
  nothing for it. It also takes over by itself where XeFG doesn't start or fails eight times in a row; the menu says so then, and the log says why.
- `CatchUp=1`, on by default and only in the ini, is for the time after a game stood still for a moment. Its pictures came faster than they could be shown then,
  and where the graphics card only just keeps up with the frames the line behind the display stayed: at 60 pictures a second and 4x the delay went from 20 to
  over 100 ms after a stop of 0.2 s, and was there for half a minute (`tests/standalone/pacer_test.cpp` plays it through). Now a picture that has a newer one
  behind it already is shown without frames, never two in a row, and the display is up with the game again within a few seconds. With a card that is too slow all the time
  no picture of the game is left out any more, and the delay is a third shorter. `0` is as it was.
- `PresentMark=1`, on by default and only in the ini, puts a time stamp that nobody reads behind each frame that is shown, on NVIDIA's cards. The author of
  mGPU-Optiscaler-Plugin found that frames from a queue of their own on the game's card come out more evenly with it: 0.3 to 0.4 ms off the beat in place of
  1.0 to 1.5, by PresentMon on an RTX 3080. `2` does it on every card, `0` never.
- `VMotion=1`, on by default (in the menu: **V Motion**), has V Motion find the motion between two pictures, for XeFG's frames and for Frayxel's. `0`: Optical F5Low
  for XeFG, and Frayxel's own search for its frames, as before. Where the game's own vectors are known, XeFG goes by those.
  Each place has one vector, the one that fits it, and what is taken from where is in `src/standalone/shaders/VMotion.hlsli` and `NOTICE.md`.
  Measured with 14 drawn scenes and 8 pairs of the Middlebury set, whose motion is known, on a processor (1280 x 720, Direct3D 12 by vkd3d-proton). No graphics card
  has measured it yet:

  | | V Motion | Optical F5Low | Frayxel | Laminar, its best |
  | --- | --- | --- | --- | --- |
  | Places that are off by more than a pixel | 11.7 % | 23.3 % | 25.4 % | 20.6 % |
  | XeFG's frame against the scene at that moment | 37.1 dB | 34.1 dB | 34.3 dB | 35.5 dB |
  | Time for a pair of pictures | 60 to 80 ms | 306 ms | 158 ms | 242 ms and more |

  XeFG's frame with the true motion is at 38.2 dB, so that is the most there is to get. Frayxel's frames are at 36.9 dB with it and 34.1 with Frayxel's own search. A fence whose bars are all
  alike is where the others are still better.
- `FrayxelPairs` (in the menu: **Two frames at once**) is for Frayxel with three frames for a picture or more. Two frames that lie opposite each
  other, as a quarter of the way and three quarters, are made in one pass, which reads the two pictures once. They are the same frames to the last
  bit. On the processor (WARP, 1280 x 720) the two take 4 to 7 % less time than one after the other; no graphics card has measured it yet. The first
  frame is what everything waits for, and is there later when it is made with another one, so with 1, as it is at first, only the frames behind it are
  paired: from 5x on. 2 pairs all of them, from 3x on. 0 never does.
- `FrayxelRails=1`, on by default and only in the ini, has Frayxel look a second time at railings, fences and stripes that go by: a search takes the next
  rail for this one, and the lines break. Frayxel's author measured 9 % less error at such places, none in scenes without them, and 0.03 to 0.5 ms for a
  picture at 1920 x 1080 on a T600 and on integrated graphics.
- `FrayxelRank=1`, on by default and only in the ini, has Frayxel pick the motion of a place from nine: its own, its neighbors', those of a second search at an
  eighth of the size, and the one of the way back. A formula that was fitted to pictures of games decides, a place that leaves the picture or has no neighbor that
  goes along keeps what it had, and the motion is smoothed once. On 70 pieces from nine games Frayxel's author measured 1.7 % less error at 2x and 1.0 % at 6x,
  for 0.1 to 0.2 ms on a T600 laptop card. `0` is Frayxel as it was.
- `FrayxelParts=1` and `FrayxelSharp=1`, on by default and only in the ini, are for fine things that go by, as leaves, gravel and wires. The first works out
  Frayxel's motion to a part of a pixel, the second reads the two pictures more sharply between their pixels. On made-up scenes the frames are off by 24 to
  43 % less with both, and the motion by 0.18 pixels in place of 0.58 (`tests/standalone`). `0` is quicker.
- `FrayxelStill=1`, on by default and only in the ini, is for an interface that is drawn into the game's picture. What stays where it is on the screen while
  the scene goes by under it is shown as the two pictures have it, and the scene beside it moves on as it does around it.
  On made-up scenes the frames are off by 42 to 62 % less there. In a quick turn a few specks stay beside the letters. `0` is quicker.
- `TargetFps` (in the menu: **How many**) shows frames at a rate of its own instead of a multiple of the game's: 1 is the display's rate, any
  other number is taken as it is, for example 144 from a game that runs between 50 and 70. The frames are made for exactly the moments they
  are shown at, so they stay even while the game's rate goes up and down. Up to five are made for a picture. Compared with a multiple it costs
  a little more delay, and fewer of the frames are the game's own. An older `libxess_fg.dll` can't do it; the number of frames is
  automatic then, and the menu says so. Where the game is quick enough for the rate by itself, with 3 % to spare for a second and a half, no frames are made:
  the graphics card has less to do, and the delay of a picture is gone. They are back a quarter of a second after the game gets slower. Not with Frame Warp on.
- `LeastFps=10` (in the menu: **No frames under**) is the number of pictures a second under which the game is shown without frames between its
  pictures, because too much has moved from one to the next. `0` makes them always.
- `SkipRepeats=1` leaves out pictures that the game shows more than once, as many do that are held to 30: the frames go between those that
  differ. Every picture is compared with the one before it until it's clear that the game has none.
- `MendEdges=1` (in the menu: **Fill in the frames' edges**) is for the strips along the edges of the picture. What comes into the view there while
  it turns is only in the newer of two pictures, and what leaves it only in the older one. The frames between them get it from the picture that has
  it, along the motion. What stands still, as an interface does, and places where the motion isn't clear stay as they were made. It does the most
  with the game's own motion vectors (`SceneData`); the optical flow has nothing to compare at the very edge, so the motion a little further in is
  taken there.
- `Notices=1` puts a line on the screen for ten seconds, once, when the graphics card can't make the frames in time. The menu shows it as long
  as it's so.
- `EvenPictures=1` (in the menu: **Even out the game's pictures**) is for games that need short and long for a picture in turn, as with a shadow
  that is drawn in every second one. They move unevenly although the frames come evenly. The short pictures are held back a little, by 4 % of the
  time between two pictures and 2.5 ms at most. Games that don't do that aren't touched. Not from outside the game.
- `EaseOff=1` (in the menu: **Give a full graphics card some room**) is for games that stutter because the graphics card works all the time: a
  picture that takes it longer is late then, as nothing is left to make up for it. When the card is full and at least 4 in 100 pictures come late, for
  five seconds, the game is held to 5 % fewer pictures, up to three times. Once it has run smoothly for ten seconds it gets a step back, later if
  that brought the stutter back. A full card alone changes nothing, and if two steps don't help, the game has all of its pictures again. In made-up
  games with a picture in 15 that takes 60 % longer, late pictures went from 6.6 to 0.6 in 100 for 5 % fewer pictures; a game that waits for every
  single picture has nothing from it. Off by default, untried in a game, and not from outside the game.
- `LimitAtStart=1` (in the menu: **Slow the game down before a picture, not after it**) is about where a game that is slowed down for
  `LimitToDisplay` or `EaseOff` waits. Without it it waits with a finished picture, and what the player did waits in it. With it the game begins
  each picture just so long before it is due as it needs for one, and 1.5 ms are left. In made-up games, from the input to the picture: 25 ms
  became 11 with a limit of 40 for a game that needs 8 ms and the graphics card another 8, 50 became 35 where the game thinks and draws on two
  threads, 33 became 16 with a limit of 30. The pictures come as evenly as before. A single picture that takes 30 ms longer is 15 ms later than it
  was, as nothing is left to hide it. Off by default, untried in a game, and not from outside the game. After xiaohu-launcher's `reflex/start.rs`
  (GPL-3.0).
- `OutsideGpuPriority=1` is only for `XeMFG-Host.exe` started by itself: it asks Windows for the high priority class on the graphics card, so that
  its frames are ready in time when the game fills the card. The game loses a little for it. Windows gives it only to a program started as an
  administrator; else nothing changes, and `XeMFG-Outside.log` says so. Off by default. What it does for the frames isn't measured yet: a software
  renderer has no such scheduler, so that takes a real card.
- `PaceByGame=1` (in the menu: **Show the frames at the game's own pace**, off) shows each frame as long after the moment of the game's time that it
  shows as every other one, instead of at an even beat. What moves between two pictures goes by how long the first one took, so frames that come evenly
  show a motion that isn't even where a game's pictures take long and short in turn. On made-up games (`tests/standalone/pacer_test.cpp`) the motion is
  off by 0.01 to 0.25 ms on average in place of 0.15 to 1.1, with the same latency or a little less. It goes by when the game began to work on a
  picture; a game that evens out its own time, or begins its pictures long before, can look worse with it. Not in use at a steady rate. The way of
  ORBITA-FG's clock; no real game has shown it here yet.
- `CopyAhead=1` (in the menu: **Get every frame ready before its moment**) copies a frame into the display's buffer 1 to 6 ms before its moment,
  by how long that took lately, and only hands it over at it. The frames come more evenly then. With Frame Warp a frame is turned by the mouse at
  the last moment, so it isn't done there.
- `FramesOn=1` or `2` (in the menu: **Graphics card for the frames**, `0`) is for a computer with two graphics cards. The second one makes the frames and
  shows them, and the first has all of its time and memory for the game. `1` is the card that the display is connected to, `2` another one than the
  game's. Connect the display to the card that makes the frames: otherwise Windows brings every one of them back. Each picture, and the game's depth and
  motion vectors where they are read, goes through the computer's memory once: 15 MB for a picture in 2560x1440, which can't take less than 2 ms on each side of
  it over PCIe 4.0 x4, or 1 ms with eight lanes. The log has what the game's side takes on your computer. A card that is too slow for all pictures leaves some out. The
  author of the mGPU plugin for OptiScaler, where the idea is from, saw 32 to 40 % more frames a second with an RTX 3080 and an RX 6600 at 3x than with the RTX
  3080 alone, and 34 ms more latency than without generated frames. **Nobody has run this one on two cards yet**: it was tested with Windows' software
  renderer in the place of both.
- `LowLatency=1` (in the menu: **Keep the game from working ahead**) is for games that the graphics card holds up: their pictures wait for it,
  and with them what you did. The game goes on to its next picture later then, by a part of the time that its pictures wait, and by 150 ms at
  most. It is learned while you play and changes nothing where the processor is what holds the game up. When a scene gets lighter it lets go at
  once. The game's pictures begin more evenly with it, too: it keeps to the beat of the last ones instead of following every picture that the graphics
  card is through with a little sooner or later. Games with Reflex, Anti-Lag 2 or XeLL do better with those.
- `OneMorePicture=1` (in the menu: **One more picture on its way while the game is held back**, on) is for games that begin a picture only when the display
  has taken the one before: DirectX games with a waitable swap chain and room for a single picture, and Vulkan games that wait for the last picture they
  showed. Held back for `LimitToDisplay`, `EaseOff` or `LowLatency`, such a game waits twice, misses the limit again and again and moves unevenly. It may have a
  second picture on its way then, and has its own number back, exactly, once it isn't held any more, or once the limit holds fewer than 4 of 128 pictures, as in
  a scene that is too much for the graphics card. What the game itself asks for always goes before. Games
  that don't wait, that have room for two or more, or that never miss the limit aren't touched, as one more picture can also be one more of delay. In made-up
  games (`tests/standalone/pacer_test.cpp`) 44.8 to 55.2 pictures a second became the 46.1 and 58.0 of the limit, and their distance, off by 1.2 to 3.3 ms
  before, even, for 0.3 to 2.1 ms more delay. With `LowLatency` 29 became 40 and 51 became 76, for about 1 ms. The menu and the log say what such a game has.
  The idea is DLSSNR-AMD's (MIT). Direct3D 9 and OpenGL have nothing that a game could wait for this way. Nobody has tried it on a graphics card yet, and not
  from outside the game.
- `AntiLagNotice=1` (in the menu on a Radeon: **Tell Radeon Anti-Lag about the frames**, off) is for when Anti-Lag is on in AMD's software and the
  picture stops again and again at four frames for a picture and more. The driver's Anti-Lag then waits for the wrong frame, up to 200 ms; before every
  frame it hears that frames are generated. OpenNR-OptiScaler found that. Whether it happens here, where a frame is only a copy, isn't known: no
  Radeon has run it yet. Turning Anti-Lag off in AMD's software is the other way.
- **Measurements** in the menu (`Measurements=1`) puts a table on the screen: how long the processor is at a picture and how long the game is held
  in the call that shows it, when the graphics card is through with it, what holds the game up, how evenly the frames come, how far the motion is
  from where it should be, and the time from the game's start of a picture, or from a mouse click, to the display. Under it is what the graphics
  card says of itself, asked once a second: how busy it is, its clock, temperature and power, the game's memory on it, how much of that had to go
  into RAM, and on NVIDIA's cards why the clock is held back. What it doesn't say isn't there. No administrator's rights are needed. **Into a file**
  writes every frame to `XeMFG-Measurements-<date>.csv` beside the ini, with the columns that PresentMon has (`--v2_metrics`), so what reads
  PresentMon's files reads it, `tools/present_cadence.py` as well; four columns more at the end are the graphics card's clock (MHz), power
  (percent), temperature (Celsius) and the game's memory that went into RAM (MB). What only Windows knows says `NA`: when the graphics card began
  with a picture and how long it worked at it. The display's times are DXGI's; where it has none, the table goes by the calls and says so.
  - PresentMon itself: started with `--track_frame_type`, it is told which frames are the game's and which are generated.
- **Test the latency** in the menu (or `LatencyKey`) moves the mouse to and fro twenty times and measures how long it takes until the view turns:
  the whole way from the mouse through the game and the frame generation. It needs a game that is looked around in with the mouse, at a place where
  nothing happens. The part of the display and of the mouse itself isn't in it.
- **Record a test** in the menu (or `TestKey`) takes two minutes after the menu is closed: the game without generated frames, at 2x, 3x and 4x for
  fifteen seconds each, then the same backwards, so that a scene or a graphics card that changes meanwhile counts the same for each. Stay in one place
  and look around slowly, or walk the same way over and over: a picture that stands still gets no frames. Nothing is drawn over the frames while they're measured. `XeMFG-Test-<date>.zip` beside the ini then has a table
  (`test.txt`: frames shown and pictures of the game a second, the slowest hundredth, how even the motion is, the latency, the time that the generated
  frames take, how busy the graphics card is, its clock, heat, power and memory), every frame's times (`frames.csv`), the settings and the logs. The
  names of the player and of the computer are taken out. Nothing is sent. The menu or the key again ends it early, and then no file is written.
- `SceneData=1` (in the menu: **The game's own depth and motion**, takes effect at the next start) looks for the depth and the motion vectors that
  the game itself draws with, in Direct3D 11, 12 and Vulkan games: in its upscaler's calls (DLSS, XeSS, FSR, and in Direct3D 12 an FSR 2 that is
  built into the game), in Unity's cameras, or among what it draws. A Direct3D 8 to 11 game on DXVK counts as Vulkan. In a 32-bit game it is only
  looked for among what the game draws. Where it finds them they replace the motion estimated from the picture; where it only finds the depth, the
  estimate gets better. The menu says what it found. It is off because it hooks the game's drawing: if a game doesn't get to its first picture with
  it, the next start goes without it.
- `FindMovers=1` (in the menu: **Search for what moves by itself**, on) is for games where `SceneData` finds the depth and the camera, but no motion
  vectors. What stands still moves on the screen as the camera says. What moves by itself is searched for in the two pictures, with
  [MFG-Unlocker](https://github.com/dashdogy/MFG-Unlocker)'s shaders, and written over that. With `0` the optical flow is asked for it. On a scene
  whose motion is known exactly the search is right more often for everything that was measured (`tests/motion_truth`). Its programs take the driver
  some seconds, on a thread of their own; until then the optical flow does it.
- `TwoMotions=1` (in the menu: **Check the game's motion vectors**, off) is for games where `SceneData` finds motion vectors. A game's vectors leave out
  shadows, smoke, what is seen through glass, and what only a shader moves: those are dragged along with what is behind them. With `1` the motion is looked
  for in the pictures, too. Where the game's vector and the one that was found disagree, the two pictures decide: the found one is taken where it fits them
  at least twice as well, else the game's stays. With Frayxel, which always looks for the motion, it is the other way round: a game's vector goes in place of
  Frayxel's where it fits the pictures about as well. Not tried on a graphics card or in a game yet.
- `FindInterface=1` (in the menu: **Leave the game's interface out of the frames**) looks for the picture as it is before the game's interface goes
  over it, and hands it to the generator beside the finished one. The interface then stands still in the frames between the game's, instead of being
  moved with what is behind it. In Direct3D 9 and 10 and in OpenGL it works by itself, else with `SceneData` or `SuperResolution`. Two ways of drawing an interface are known: with transparency over
  the finished picture, and into a texture of its own that the game's last pass lays over the scene. For that one the pass is drawn once more, with
  an empty texture in the interface's place. In Direct3D 12 the texture has to be drawn and laid over in the same command list. An interface over the
  finished picture may be on other command lists than the scene there, as in games that record them on several threads: the picture is kept before the first
  draw of a list that begins with interface, three times in a picture at most, and is only used where the list before it ended with the scene, and once 15
  frames with motion fit. Not in games that use Direct3D 12's enhanced barriers. The two pictures are
  compared all the time: only when they differ in less than a quarter of the screen, at places that stay where they are, is it used. It is off by
  default, no game has been tried with it.
  In Vulkan games, and older ones on DXVK, only the first way is known, and only where the interface is drawn in a render pass of its own: a picture can't be
  copied inside of one. It is copied before the first pass over the finished picture that keeps what is there, and once 15 frames fit it is used.
  In Direct3D 9 and 10 and in OpenGL only the first way is known: the picture is kept before the first draw that is blended over it without a look at the depth, behind the
  last one that isn't. When that turns out to be a tint or a glow over everything, the draw behind it is tried, up to eight of them.
  `XeMFG-Standalone.log` says when the picture is found or given up. A change of the setting needs a restart of the game there.
- `SuperResolution` (in the menu under the depth and motion) makes a larger or smoother picture out of the game's and the ones before, for games
  that have no upscaler of their own, or an FSR 2 that is built into a Direct3D 12 game: 1 is DittoSR, which is part of this, 2 is XeSS, 3 is FSR, 4
  is DLSS. It works with the game's own depth and motion vectors, so it is there once `SceneData` has found them, and turns that on. **The game
  draws** (`DlssMode` in the ini's section `[SceneFeed]`) is how many pixels are left to the game: Unity, Unreal, FromSoftware's and some other
  engines are asked for the smaller size by themselves; with the others it only smooths the edges. The menu's line says what runs and from which
  size to which. It stays out of games that call an upscaler themselves. A 32-bit game can only have DittoSR: there are no 32-bit dlls of the
  others. When no picture came for half a second (a menu, a loading screen), it starts anew, so nothing of the last scene is left in the next one.
  - `SrSharpness` (in the menu: **Sharpen what it makes**), 0 to 100, sharpens its picture with FSR 1's RCAS before the game goes on with it. It is 0, so
    off. `Sharpness` is another one: for a picture that is scaled up to the window (`Scaler`).
  - `SrTrails=1` (in the menu: **Less of a trail behind what moves fast**) is for something in front that goes by quickly and leaves some of its color
    behind. What it has just uncovered gets a motion vector that points off the screen, so the upscaler starts anew there, and where it was up to two
    pictures ago the finished picture stays within the colors that the game draws there now.
  - `SrSteady` (in the menu: **Fewer blinking dots**), 0 to 100, is for the dots that shadows, reflections and hair at half the size leave. A pattern of
    every other pixel is evened out, and the picture is mixed with the one before, along the motion and within what is around each pixel now. In the
    test's scene, which stands still, the dots change by 0.5 of 255 levels from picture to picture instead of 3.1. Fine things in motion can get a
    little softer. Both run behind whichever upscaler is chosen, before `SrSharpness`, and are off by default: no game has been tried with them.
  - `SrClean=1`, on by default and only in the ini, is for pixels that are no number (NaN or infinite), as some games with HDR have them in very bright
    places. An upscaler makes a black square of such a pixel, which stays for some pictures. It takes the color of what is around it instead, and a motion
    vector like that is 0. All others go through unchanged, byte for byte, and the log says when a game has such pixels.
  - `SharperTextures=1` (in the menu: **Sharper textures**), while the game draws fewer pixels: its samplers take the versions of the textures that fit
    the whole size, as an engine with an upscaler of its own does. It adds to what the game sets itself. Not in Unreal, which does it by itself.
  - `Ssgi=1` (in the menu: **Light from surface to surface**, off) is SSRTGI, global illumination with rays on the screen, for games that have no ray
    tracing: a lit red wall makes the floor beside it red, and corners get darker. It works on the picture and its depth before super resolution gets them,
    so it takes the size that the game draws, the interface isn't in it, and the upscaler evens out its noise. With `DlssMode=dlaa` the game draws all its
    pixels. Compute shaders do it, on every graphics card. Only what is on the screen gives light: nothing comes from behind the camera or from what
    something else hides. Fog and glass get the light of what is behind them. `SsgiLight` and `SsgiShade` are how much, `SsgiReach` how far it looks,
    `SsgiQuality` how much, and `SsgiShow` shows the shade, the light or the reflections alone, or which way the surfaces face. In a room whose light was followed ray by ray, `tests/ssgi`
    says how far off it is. No game has been tried with it.
  - `SsgiAway` 0 to 100 (0: off, in the menu: **Less of it in the distance**) is for fog: from some distance on there is less of the light, the shade and the
    reflections, and at twice of it nothing. A game doesn't say how long its meters are, so the distance goes by its near plane: with one at 10 cm it begins at
    900 m at 1, at 30 m at 50 and at 1 m at 100. `SsgiMost` 1 to 10 (0: off) lets a surface get at most so many times its own color, so that something dark beside a bright
    floor isn't veiled. `SsgiBright=1` leaves the shade off what is bright. All three are after DittoSR's Relight.
  - `SsgiRelief` 0 to 100 (0: off) lets that light go by bricks, joints and grain as well. The depth has none of that, so it is guessed: what is darker
    than what is around it lies deeper. In the test's room the light then changes the way it should where joints are dark (0.72 of 1), and not where only
    the sun shows the relief (-0.17).
  - `SsgiNormals` (0: off, 1: Unreal games, by the name of their file, the default, 2: any game) looks for the picture of its own normals and roughness that
    an Unreal game draws on its way, and takes those instead of the guess. In the test's room the light goes with the rays by 0.93 of 1 then, and is
    off by a sixth less. With them `Ssr` also knows how smooth a surface is: only what is smooth mirrors, walls too, and rough ground doesn't. How the
    game's camera is turned is worked out from the depth, and where the normals don't agree with that they are left alone. The log says which
    (*the game's own normals agree with the depth*). Only for games that draw them so (deferred shading), on Direct3D 11 and 12.
  - `Ssr=1` (in the menu: **Reflections on level ground**, off) has floors, streets and still water mirror what stands on them, as if they were wet. A game
    doesn't say how smooth its surfaces are, so whatever is flat and faces up does it, and walls, grass and rubble don't. It works in the same place as
    `Ssgi`, with or without it. `SsrStrength` 0 to 200 (100: as much as water does), `SsrBlur` 0 to 100. Only what is on the screen is mirrored. No game has
    been tried with it.
  - **In place of the game's own anti-aliasing (TAA)** (`GameTaa=0` in the ini's section `[SceneFeed]`) puts it where the game's temporal anti-aliasing
    is, before the interface is drawn, and leaves the game's out. Leave the game's on in its settings: its pass is what is looked for, and until it is
    found with the camera's offset the game's stays. That works by what a pass reads and writes, so in Unity, Unreal and other engines with a plain
    one. Direct3D 11 games known by the shader of that pass: Fallout 4, Middle-earth: Shadow of War, Deus Ex: Mankind Divided, Mortal Kombat 11 and
    GreedFall, untried so far. Another version of the game may have another shader, and then it isn't recognized.
  - One more game can be tried without a new build: `KnownTaa=ps,61cc29e6,0,1,2,4,uv,1,-1` in the same section is Fallout 4's entry. It is the kind of
    shader and its number, which `XeMFG-Standalone.log` has in its lines `game effect trace` and `game compute trace`; the slot of the picture and the
    number of the target with the result; the constant buffer with the camera's offset (-1: not among the pass's) and the offset's first float in it;
    its unit (`pixels`, `half_pixels`, `uv` or `clip`); and 1 or -1 for each axis, so that it is how the picture moves, right and down.
  - The package ([PACKAGES.md](PACKAGES.md)) has the folder `XeMFG-SR` with Intel's two XeSS dlls AMD's two dlls of SDK 2, FSR 4 for
    older Radeons and OpenSR already, and UnityUpscalerBridge in a folder beside it. `Get-files.bat` gets NVIDIA's `nvngx_dlss.dll` into it.
  - XeSS: `libxess.dll` from Intel's XeSS SDK in a folder `XeMFG-SR` beside the standalone. On an Arc graphics card, `libxess_dx11.dll` from the same
    SDK beside it lets a Direct3D 11 game with UnityUpscalerBridge have XeSS without the way through Direct3D 12 and back. That one doesn't go with
    `SrSharpness`, and hasn't been tried on a card yet.
  - FSR: `amd_fidelityfx_loader_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll` from AMD's FidelityFX SDK 2, or `amd_fidelityfx_dx12.dll` of
    SDK 1, in the same folder. That upscaler has FSR 4 for the RX 9000 and FSR 3.1 for the others.
  - FSR 4 on an RX 6000 or RX 7000:
    [fsr4-shader-performance-overrides](https://github.com/zgauthier2000/fsr4-shader-performance-overrides) (GPL-2.0) has AMD's upscaler of FSR 4.1.2 with
    rewritten shaders. Put the folders `exact` and `lossy` of its archive for your graphics card into `XeMFG-SR`, and pick **FSR's shaders**
    (`FsrShaders=1` or `2`). The package has the archives for all four kinds of cards in `XeMFG-SR\fsr4`, and the mod takes the one for yours; what is in
    `XeMFG-SR\exact` and `lossy` goes first. AMD's own two dlls aren't needed for that. The menu's line then says `FSR 4.1.2-exact` or the like.
    - Exact makes AMD's own picture, in less time: by its author 3.14 ms in place of 4.83 ms (RX 7800 XT, 3840x2160).
    - Lossy runs FSR 4's network in every other frame only. It is quicker again and a little softer, and what gets brighter follows a few frames late.
    - Its author says: only in single-player games, anti-cheat software can take a changed dll for tampering. It has nothing for the RX 9000, whose own FSR 4
      is another one: leave `FsrShaders` at 0 there.
    - Tested with the archive for graphics built into the processor (2026-11-22), on Windows' software renderer: both are loaded, and exact's picture was
      31.2 dB from the scene drawn at the full size, FSR 3.1's 25.1. The two archives for the RX 6000 and RX 7000 are untried here.
  - FSR 4 and DLSS's networks on Intel's Arc graphics: an `nvngx.dll` that runs them on the matrix units (XMX), made for OptiScaler. Its properties say
    "FSR 4 and DLSS on Intel XMX", and the package has it in `XeMFG-SR\arc`. It is taken on Intel's cards with these units only. With `SuperResolution=3` and
    `FsrShaders` at 1 or 2 it is tried before the package's FSR 4, which takes over where it doesn't run. With `SuperResolution=4` it does DLSS, which needs
    an `nvngx_dlss.dll` from NVIDIA beside it in `arc` (`Get-files.bat arc`). Only in single-player games. Untried here, by what it exports only.
  - Older cards, as the RX 5000 and the GTX 10 and 16: [HelixSR](https://github.com/lonewolf0622/HelixSR)'s `amd_fidelityfx_dx12.dll`, with the files that its
    setup puts beside it, in place of AMD's two dlls, and `SuperResolution=3`. It answers as AMD's SDK 1 does, with its own upscaler as the first one.
    Untried here, by its texts and by how the standalone calls it only.
  - DLSS on an RTX graphics card: `nvngx_dlss.dll` in the same folder, from NVIDIA's DLSS SDK or from a game. NVIDIA's driver has the rest.
    `DlssPreset` (in the menu: **DLSS preset**) picks the network.
  - Quicker DLSS on an RTX 50, and as a trial on an RTX 40: [Odd DLSS](https://github.com/Oddalliance204/Odd-DLSS) (MIT) runs NVIDIA's networks K and M with
    kernels of its own. The package has its 1.2 in `XeMFG-SR\odd-dlss`. It reads the networks from an `nvngx_dlss.dll` 310.5 or newer in
    `XeMFG-SR`, and runs when you pick `DlssPreset` 1 (K), 14 (M) or 15 (M, quicker and a little less exact). By its author they are 1.4 to 1.5, 1.2 and 1.35 times as fast as NVIDIA's own
    (RTX 5060 for laptops, 1920x1200). The other presets stay NVIDIA's, and so does everything on an RTX 20 or 30.
    Only for single-player games: anti-cheat software can take it for tampering. Untried here, by its source only.
  - DLSS on an RTX 20 or 30 with kernels of its own: a package that is made for OptiScaler's folder `custom`, as the super resolution of
    [dlssg_for_sm86](https://github.com/sdli1995/dlssg_for_sm86) (`dlssg-sm86-optiscaler-…`, 0.4.4 is the version that this was written for). Put its
    folder `custom` as it is into `XeMFG-SR`, so that there is `XeMFG-SR\custom\dlssg-sm86\dlss\…nvngx.dll`, don't rename anything in it, and pick
    `SuperResolution=4`. It goes before every other DLSS there. What it is set to is in its own ini. When it doesn't run on your graphics card the log says so and DittoSR does it.
    Untried so far: only the calls to it are tested.
  - DLSS on a Radeon RX 9000: [OpenSR](https://github.com/OpenNeuralRendering/OpenSR), which has kernels of its own for DLSS's networks K, L and M. Put its
    `OpenSrRuntime.dll` and its folder `opensr` in `XeMFG-SR`, with an `nvngx_dlss.dll` 310.5.3 or newer beside them, and pick `SuperResolution=4`.
    `DlssPreset` 11, 12 and 13 are K, L and M; every other number is K, the quickest. The first start makes the networks ready for your graphics card, which
    can take a while: DittoSR does it until then. RX 7000 (with the folder `opensr-gfx11`) and RX 6000 (`opensr-gfx103`) are experimental in OpenSR. An RX 6000
    has only K, and so do `nvngx_dlss.dll` 310.2.1 and 310.3.0: K goes instead of L or M then. OpenSR 0.1.5 is the version that this was written for.
    Untried so far: only the calls to it are tested.
  - DLSS on a Radeon with a replacement of NVIDIA's NGX, such as [d4r](https://github.com/countervolts/d4r)'s `nvngx.dll`, with `nvngx_dlss.dll` and
    what else it needs beside it, in `XeMFG-SR` or in `XeMFG-SR\d4r` (of d4r the whole folder `d4r`, with the networks that its installer makes). Untried: such replacements are made for OptiScaler.
  - In a Unity game (64-bit, Direct3D 11 or 12), [UnityUpscalerBridge](https://github.com/cdozdil/UnityUpscalerBridge) can say where it goes: put its
    `UnityUpscalerBridge.asi` and `UnityUpscalerBridge.ini` beside the standalone's `.asi`, where the same ASI loader finds them, set `SuperResolution` to
    1, 2, 3 or 4 before the game starts, and pick TAA in the game's settings. The bridge takes the place of the game's anti-aliasing and calls DLSS, and
    the standalone answers these calls with the upscaler you picked, on every graphics card, before the interface is drawn. `UrpRenderScale` in the
    bridge's ini is how much smaller a game with URP draws, `ForceTaa=true` is for games without TAA. The depth and the motion vectors of these calls are
    what the frames are made with, and with `Hudless=true` in the bridge's ini they are made without the interface, which then stands still over them.
    `DlssMode` and `GameTaa` mean nothing there. DLSS that the game calls itself stays as it is. Untried in games so far.
  - The dlls have to be in that folder: beside the game's `.exe` they'd be taken for the game's own. Where one is missing or refuses the graphics card,
    DittoSR does it, and `XeMFG-Standalone.log` says why.
- `FrameWarp=1` (in the menu: **Turn the frames with the mouse**) turns every frame, the game's own and the generated ones, to where the mouse
  points right before it is shown. Looking around has next to none of the game's and of frame generation's delay then. Only turning gets
  quicker, not walking or shooting. It needs a few seconds of looking around in the game to find out how the view follows the mouse, and the
  menu says when it knows. A camera that glides on after the hand is found out about as well. So is how wide the
  game's view is and how far down its camera looks: until then the view is taken for 90 degrees from left to right at 16:9. What stands still on the screen (the interface, a weapon, the inside of a car) stays in place once it has been
  seen standing still while the view turned. A hero seen from behind is held as a whole or turned as a whole,
  and a weapon that sways after the view stays held by its own movement, with the scene close beside it turned like the rest.
  With `WarpNear` (in the menu: **What is nearer stays still**) and `SceneData=1`, what is nearer than that stays in place as well, for a weapon that
  sways. Where a game's picture begins isn't known here, so it is taken for 0.1 m: 75 is 0.75 m then. In other games find the value by trying. In a quick turn, what comes into
  the view at an edge is taken from the game's own pictures before and behind the frame, and only what neither has is stretched. It pauses while
  there is a cursor. It is off until you turn it on.
  - `WarpMost`, 3 to 25 (in the menu: **Turned by at most**), is how many degrees a frame is turned by at most, 15 at first. It only matters in quick
    turns. With more the view follows a flick closer, and more of the edge that it goes to is stretched, as the game hasn't drawn that yet. Untried
    in games so far.
  - `WarpLate=1` (in the menu: **Read the mouse as late as possible**, experimental, off at first) keeps the turn new until the graphics card gets to
    the frame. Without it the turn is from when the graphics card was told, and a full one may only get to it later. It gains that wait and nothing
    else; `XeMFG-Standalone.log` says how long it is, and by how much the turn is newer with this. Not tried on a real card so far.
  - A gamepad's right stick works as well: the frames are turned to where the view would be by now for how the stick was pushed. The one of the two
    that moved last counts. It takes a gamepad that Windows has as an Xbox controller (XInput); others need Steam Input or the like. Untried so far.
- Turn off other overlays for the first try (RTSS, Steam, Discord, ReShade), and add them back one at a time.

If the game doesn't get to its first picture, the next start goes without the standalone. `Enabled=0` in the ini turns it off for good; removing
the `.asi` removes it.

## What to report

Game, its API, 32 or 64-bit, graphics card and driver, base frame rate and what is shown, and these files from the game's folder:

- `XeMFG-Standalone.log`, or from outside the game `XeMFG-Outside.log` beside `XeMFG-Host.exe`. The one of the time before is kept as `.previous.log`: if the
  game went down and you started it again, that is the one to send
- the mod's own log (`dlssg_to_xefg*.log`)

Best is **Record a test** in the menu, which puts all of them into one file (`XeMFG-Test-<date>.zip`). Before a drop of the frame rate, a rhythm that
isn't even, or a latency is reported, this tells more than words.

For stutter, start the game with the environment variable `XEMFG_STANDALONE_RECORD=C:\temp\record.csv` and send that file, too: it has the times
of every frame.

## Known limits

- Under ten pictures a second (`LeastFps`) nothing is made between them: too much has moved by then. The game's own pictures are shown as they come.
- The interface is part of the picture, so it is interpolated with it.
- Without the game's own depth and motion vectors (`SceneData`), thin and fast things are where artefacts show.
- It adds latency: about half a frame of the game and the time to make the frames, at a rate of its own (`TargetFps`) up to a whole frame of
  the game. Frame Warp hides it for looking around with the mouse.
- A game that draws anything new into every picture, like film grain or a clock, has no pictures that are the same.
- Direct3D 12: the `.asi` has to be loaded before the game makes its swap chain. Vulkan: before it makes its device.
