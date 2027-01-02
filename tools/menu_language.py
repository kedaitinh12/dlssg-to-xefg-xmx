#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The menus' words and the files of the other languages (languages/<code>.po, src/MenuLanguage.h).

  menu_language.py template <file>   every English text of the menus, with nothing beside it: the start of a new language
  menu_language.py update <po> ...   puts new texts into a language's file and takes the ones that are gone to its end. What is translated stays
  menu_language.py check <po> ...    fails where a translation can't be used: numbers that are missing in it, a file that can't be read.
                                     Texts that nobody has translated are only counted, the menus show them in English

The texts are read from the code, from the calls that show them. A new line in a menu doesn't need anything here.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- C++'s strings, and the call that each is in ---------------------------------------------------------------------------------------------

TOKEN = re.compile(r'''
    (?P<space>\s+ | //[^\n]* | /\*.*?\*/ | ^[ \t]*\#(?:[^\n\\]|\\\n|\\.)*)
  | (?P<string>(?P<wide>L|u8|u|U)?"(?P<text>(?:[^"\\]|\\.)*)")
  | (?P<char>'(?:[^'\\]|\\.)+')
  | (?P<name>[A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w*)*)
  | (?P<number>\d[\w.']*)
  | (?P<other>.)''', re.X | re.S | re.M)

ESCAPES = {'n': '\n', 't': '\t', 'r': '\r', '0': '\0', '"': '"', "'": "'", '\\': '\\', '?': '?'}


def plain(text):
    """A literal's text, \\xC2\\xB7 as the letter that its bytes are"""
    out = bytearray()
    i = 0
    while i < len(text):
        if text[i] != '\\':
            out += text[i].encode()
            i += 1
        elif text[i + 1] == 'x':
            m = re.match(r'[0-9A-Fa-f]{1,2}', text[i + 2:])
            out.append(int(m.group(), 16))
            i += 2 + len(m.group())
        else:
            out += ESCAPES[text[i + 1]].encode()
            i += 2
    return out.decode()


def strings(source):
    """(the call, which argument, every call around it, the text) for each literal. Neighbors are one"""
    tokens = [m for m in TOKEN.finditer(source) if m.lastgroup != 'space' and not m.group('space')]
    around = []
    i = 0
    while i < len(tokens):
        t = tokens[i].group()
        if tokens[i].group('string'):
            parts = [plain(tokens[i].group('text'))]
            wide = tokens[i].group('wide')
            while i + 1 < len(tokens) and tokens[i + 1].group('string'):
                i += 1
                parts.append(plain(tokens[i].group('text')))
            if not wide:
                calls = [a for a in around if a[0] == '(']
                yield (calls[-1][1], calls[-1][2]) + ([c[1] for c in calls], ''.join(parts)) if calls else ('', 0, [], ''.join(parts))
        elif t in '([{' and len(t) == 1:
            around.append([t, tokens[i - 1].group() if i and tokens[i - 1].group('name') else '', 0])
        elif t in ')]}' and len(t) == 1 and around:
            around.pop()
        elif t == ',' and around:
            around[-1][2] += 1
        i += 1


# ---- Which of them a menu shows ------------------------------------------------------------------------------------------------------------------

def part(path, first=None, last=None):
    text = (ROOT / path).read_text(encoding='utf-8-sig').replace('\r\n', '\n')
    begin = text.index(first) if first else 0
    return text[begin:text.index(last, begin) if last else len(text)]


PRINTF = re.compile(r'%[-+ #0]*[\d*]*(?:\.[\d*]+)?(?:hh|h|ll|l|z|j|t)?[diuoxXfFeEgGaAcsp]|%%')
FORMAT = re.compile(r'\{\{|\}\}|\{[^{}]*\}')
SLIDERS = {'ImGui::SliderInt', 'ImGui::SliderFloat', 'api->SliderInt', 'api->SliderFloat'}
WITH_NUMBERS = {('ImGui::Text', 0), ('ImGui::TextDisabled', 0), ('ImGui::TextColored', 1), ('std::snprintf', 2), ('snprintf', 2), ('TellOfTest', 0)}
# Keys of settings, the log, and what the code only compares
NOT_SHOWN = re.compile(r'^(Log::\w+|api->(Set\w+|Get\w+|ResetValue)|xefg_perf::Find|Find|ReadIni|PutIntoIni|readEnvOverride|ImGui::Begin|ImGui::BeginTabBar|'
                       r'.*\.(ends_with|starts_with|contains|find)|getBoolSetting|getIntSetting|wanted|assert)$')
NOT_SHOWN_HERE = {'if', 'f', 'FontFor'} # as the innermost one
NOT_SHOWN_ARGUMENT = {('HelpFor', 0), ('Group', 0), ('add', 1), ('xefg_card::Number', 1)}

# Put together from pieces in the code
TOGETHER = [
    'off: {}', 'Off: {}', 'timed: {} of 17 layers run the other one', 'timing, {} of 17 layers done', '[off: {}]', 'DP4A networks: on{}',
    "[panels slid in {} frames]", '[by the picture, cuts so far: {}]', 'Without it: {}', 'Only upscaled: {}', 'Only upscaled so far: {}', "Not on this game's Vulkan device: {}",
    "The game's picture without HUD doesn't match the frame, maybe because of {}",
    "{}: the game hasn't started it", "{}: {}, from the mod's folder", "{}: {}, the game's or the driver's",
    'DP4A Performance fell back to Fallback (DP4a) ({})', 'Padded splat: not available with XeFG {}',
]

# What a press of one of the three buttons did
TOGETHER += ['{}: nothing had to be changed.'] + [
    '{}: {} ' + n + ' changed. ' + kept + more
    for n in ('setting', 'settings')
    for kept in ('Kept when you close this menu.', "Click 'Save Settings' to keep {} for the next start of the game.")
    for more in ('', ' {} of them only count after a restart.')]


def menu_texts():
    """(where, the text, whether it is a slider's format), as they stand in the code"""
    plugin = part('src/Plugin.cpp', 'void DrawLanguage()', 'void DrawTab(void*)')
    keys = plugin.index('kAllKeys[] = {')
    plugin = plugin[:keys] + plugin[plugin.index('};', keys):]
    report = plugin.index('std::string StatusAsText()') # the report is in English, whatever the menu is in
    plugin = plugin[:report] + plugin[plugin.index('void DrawSettings()', report):]
    sources = [
        ('standalone/Menu.cpp', part('src/standalone/Menu.cpp'), lambda c, n, t: True),
        ('standalone/HostSettings.h', part('src/standalone/HostSettings.h', 'kDlssPresets', '};'), lambda c, n, t: True),
        ('PerfOptions.h', part('src/PerfOptions.h', 'kPresetTexts'), lambda c, n, t: ' ' in t),
        ('standalone/Host.cpp', part('src/standalone/Host.cpp'), lambda c, n, t: c == 'TellOfTest' or (c == 'std::snprintf' and n == 2 and len(t.split()) > 5 and 'shown at' not in t and 'v-sync' not in t)
            or t.startswith('XeMFG: ')),
        ('standalone/Warp.cpp', part('src/standalone/Warp.cpp'), lambda c, n, t: t.startswith(("The mouse can't", 'Move the mouse', 'Paused while', 'The view shows'))),
        ('Plugin.cpp', plugin, lambda c, n, t: True),
        ('hudless/FindHudless.cpp', re.sub(r'(return|\?|:) "([^"]*)"', r'\1 "[\2]"', part('src/hudless/FindHudless.cpp', 'std::string Says()', 'void Watch(')), lambda c, n, t: True),
        ('report/Report.cpp', part('src/report/Report.cpp', 'return Say('), lambda c, n, t: c == 'Say' or t.startswith('the report is written')),
        ('QueueHooks.cpp', part('src/QueueHooks.cpp'), lambda c, n, t: c == 'ov.latchHint.store'),
        ('MfgPort/Dp4aPerformancePolicy.h', part('src/MfgPort/Dp4aPerformancePolicy.h'), lambda c, n, t: t.startswith(('DP4A Performance paused', 'DP4A Performance fell',
            'Padded splat: not available with this'))),
    ]
    for where, source, wanted in sources:
        for call, argument, around, text in strings(source):
            if not wanted(call, argument, text) or (call, argument) in NOT_SHOWN_ARGUMENT or call in NOT_SHOWN_HERE or any(NOT_SHOWN.match(c) for c in around):
                continue
            slider = call in SLIDERS and argument == 4
            if (call, argument) in WITH_NUMBERS:
                text = PRINTF.sub(lambda m: '%' if m.group() == '%%' else '{}', text)
            elif call == 'std::format' and argument == 0:
                text = FORMAT.sub(lambda m: m.group()[0] if m.group() in ('{{', '}}') else '{}', text)
            for item in text.split('\0'):
                for paragraph in re.split(r'\n\n|(?:^|(?<=\n))(?:\{\})+(?:\n|$)', item): # a line that is nothing but a {} is looked up by itself
                    yield where, paragraph, slider
    for text in TOGETHER:
        yield 'put together', text, False


def key(text):
    return ' '.join(text.split())


def worth_it(text):
    """Nothing to translate: names of settings and states, pieces of a line, single letters"""
    bare = text.strip()
    letters = re.sub(r'\{\}x\{\}( of | to )?|\bms\b', '', PRINTF.sub('', bare))
    if len(re.findall(r'[A-Za-z]', letters)) < 2 or text[-1:] == ' ' or text[-1:] == ']' and text[:1] != '[' or text[:1] in ' ,.;+' or text in ('[', 'ja', 'ko', 'zh', 'sm_{}{}', 'XeFG {}.{}.{}'):
        return False
    return not re.fullmatch(r'[A-Z0-9 ]+|[a-z0-9]+(_[a-z0-9]+)+|[A-Z][a-z0-9]+([A-Z][A-Za-z0-9]*)+|(off: )?[a-z0-9]+(_[a-z0-9]+)+|Ssgi|Ssr|ms|ImGui|XeMFG standalone|notice|measurements|tabs', bare)


def entries():
    seen = {}
    for where, text, slider in menu_texts():
        if not worth_it(text.strip('\n')):
            continue
        text = '\n'.join(line.rstrip() for line in text.strip().split('\n'))
        text = re.sub(r'##.*', '', text) if '\n' not in text else text
        text = re.sub(r'(\{\}){2,}', '{}', text) # nothing says where the first one of them ends
        if worth_it(text):
            seen.setdefault(key(text), (where, text, slider))
    return seen


# ---- .po ------------------------------------------------------------------------------------------------------------------------------------------

def quoted(text):
    lines = [l.replace('\\', '\\\\').replace('"', '\\"').replace('\t', '\\t') for l in text.split('\n')]
    if len(lines) == 1:
        return '"' + lines[0] + '"'
    return '""\n' + '\n'.join('"' + l + ('\\n' if i + 1 < len(lines) else '') + '"' for i, l in enumerate(lines))


def read_po(path):
    """The head, and {key: (english, own, unsure)}"""
    head, all_of_it, english, own, state, unsure, flag = '', {}, '', '', None, False, False

    def unquote(line, number):
        m = re.fullmatch(r'"((?:[^"\\]|\\.)*)"', line)
        if not m:
            raise SystemExit(f'{path}:{number}: a quote is missing or too many: {line}')
        return re.sub(r'\\(.)', lambda e: ESCAPES.get(e.group(1), e.group(1)), m.group(1))

    def done():
        nonlocal head
        if state == 'own':
            if not english:
                head = own
            elif key(english) in all_of_it:
                raise SystemExit(f'{path}: twice in the file: {english}')
            else:
                all_of_it[key(english)] = (english, own, unsure)

    text = Path(path).read_bytes().decode('utf-8-sig')
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith('#,') and 'fuzzy' in line:
            flag = True
        elif line.startswith('#') or not line:
            continue
        elif line.startswith('msgid '):
            done()
            english, own, state, unsure, flag = unquote(line[6:].strip(), number), '', 'english', flag, False
        elif line.startswith('msgstr ') and state == 'english':
            own, state = unquote(line[7:].strip(), number), 'own'
        elif line.startswith('"') and state == 'english':
            english += unquote(line, number)
        elif line.startswith('"') and state == 'own':
            own += unquote(line, number)
        else:
            raise SystemExit(f'{path}:{number}: what is this? {line}')
    done()
    return head, all_of_it


def write_po(path, head, old):
    out = ['# A language of XeMFG\'s menus. README.txt beside it says how this works.', '# SPDX-License-Identifier: GPL-3.0-or-later', 'msgid ""', 'msgstr ' + quoted(head), '']
    last = None
    now = entries()
    for k, (where, text, slider) in now.items():
        if where != last:
            out += [f'# ---- {where} ----', '']
            last = where
        own, unsure = old[k][1:] if k in old else ('', False)
        flags = (['fuzzy'] if unsure else []) + (['c-format'] if slider else [])
        if flags:
            out.append('#, ' + ', '.join(flags))
        out += ['msgid ' + quoted(text), 'msgstr ' + quoted(own), '']
    gone = [(e, o) for k, (e, o, _) in old.items() if k not in now and o]
    if gone:
        out += ['# ---- No longer in the menus ----', '']
        for english, own in gone:
            out += ['#~ ' + l for l in ('msgid ' + quoted(english) + '\nmsgstr ' + quoted(own)).split('\n')] + ['']
    Path(path).write_text('\n'.join(out), encoding='utf-8', newline='\n')


HEAD = 'Language: \nX-Menu-Name: \nMIME-Version: 1.0\nContent-Type: text/plain; charset=UTF-8\nContent-Transfer-Encoding: 8bit\n'


def check(path):
    head, all_of_it = read_po(path)
    now = entries()
    wrong = []
    name = re.search(r'^X-Menu-Name: *(\S.*)$', head, re.M)
    if not name:
        wrong.append('the head has no X-Menu-Name, what the menu calls the language')
    for k, (english, own, _) in all_of_it.items():
        if not own:
            continue
        holes = re.findall(r'\{(\d?)\}', own)
        want = english.count('{}')
        if want and sorted(int(h) if h else i for i, h in enumerate(holes)) != list(range(want)):
            wrong.append(f'not the same {{}}: {english!r} and {own!r}')
        if k in now and now[k][2] and PRINTF.findall(english) != PRINTF.findall(own):
            wrong.append(f'not the same numbers: {english!r} and {own!r}')
        if '##' in own or any(ord(c) < 32 and c != '\n' for c in own):
            wrong.append(f'## or a control character: {own!r}')
    done = sum(1 for k in now if k in all_of_it and all_of_it[k][1] and not all_of_it[k][2])
    gone = [e for k, (e, o, _) in all_of_it.items() if k not in now]
    print(f'{path}: {name.group(1) if name else "?"}, {done} of {len(now)} texts are translated, {len(gone)} are no longer in the menus')
    for k, (_, text, _) in now.items():
        if k not in all_of_it or not all_of_it[k][1]:
            print('  in English:', key(text)[:150])
    for w in wrong:
        print('  WRONG:', w)
    return not wrong


def main(args):
    if len(args) == 2 and args[0] == 'template':
        write_po(args[1], HEAD, {})
    elif len(args) > 1 and args[0] == 'update':
        for path in args[1:]:
            write_po(path, *read_po(path))
    elif len(args) > 1 and args[0] == 'check':
        return 0 if all([check(p) for p in args[1:]]) else 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
