# From outside the game

For games that no dll can be put beside. Nothing is loaded into the game and nothing in it is hooked. Windows gives the picture of its window, and the frames are shown on a window that lies over
it.

1. Put `XeMFG-Host.exe`, `XeMFG-Standalone.ini`, `Get-files.bat` and the folder `custom` into any folder, not the game's. Run `Get-files.bat` there and choose *Intel XeFG*.
2. Start `XeMFG-Host.exe`. Its icon is beside the clock, with **Quit**.
3. Start the game **borderless or windowed**, and press **Ctrl+Alt+G** in it (`OutsideKey`). The same keys turn it off.

**End** and **Insert** work as usual.

- There is more delay than with the dll in the game.
- Limit the game to half the display's rate for 2x, to a third for 3x. It can't be slowed down from here.
- Super resolution, the game's own depth and motion, and the settings that slow a game down need the dll in the game.
- A game that runs as administrator needs `XeMFG-Host.exe` started as administrator, too.
- Whether an online game's anti-cheat minds a window over it isn't known: don't use it there.
