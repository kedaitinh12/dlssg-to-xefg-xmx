The languages of XeMFG's menus: this mod's tab in OptiScaler, and the whole menu of the standalone.

Each language is a file here, named after its code: vi.po is Vietnamese. Pick it in the menu under "Language". English is in the mod itself.
Whatever a file doesn't have is shown in English.


TO MEND A TRANSLATION

Open the .po file with Notepad or with Poedit (https://poedit.net), change what is in quotes after msgstr, and save it as UTF-8.

  msgid "Frame generation"          the English text. Leave it as it is, the mod looks for it
  msgstr "Tạo khung hình"           what the menu shows

Then pick English and your language again in the menu, or restart the game.


TO ADD A LANGUAGE

1. Copy template.pot to <code>.po, for example de.po, fr.po or pt-br.po.
2. In the first lines fill in
     "Language: de\n"
     "X-Menu-Name: Deutsch\n"       what the list in the menu calls it
3. Translate as much as you like, in any order. Names of settings in the ini files, of files and of environment variables stay as they are.

  {}        stands for a number or a name. Each one has to be in the translation as well. In another order: {0} is the first one, {1} the second
  %d, %%    the same for the few texts marked with "#, c-format"
  \n        a new line. Long lines are broken by themselves
  msgstr "" not translated yet: shown in English

A text that is used in two places has one translation. After an update of the mod, new texts are in English until the file has them.


THE FONT

The standalone menu uses Segoe UI, and another one of Windows' fonts for Chinese, Japanese, Korean or Thai. Languages that are written from the right to
the left, or whose letters change with their neighbors, don't come out right.

OptiScaler's menu has a font of its own, with Latin, Greek and Cyrillic letters, but without those with two marks that Vietnamese needs: they are shown
with one. For all of them, and for other alphabets, set under [Menu] in OptiScaler.ini

  TTFFontPath=C:\Windows\Fonts\segoeui.ttf

and restart the game.


IN THE REPOSITORY

  python3 tools/menu_language.py update languages/de.po     puts texts that are new in the menus into the file
  python3 tools/menu_language.py check languages/de.po      says what is missing or can't be used

Send a file as a pull request or in an issue, and it comes with the next build.
