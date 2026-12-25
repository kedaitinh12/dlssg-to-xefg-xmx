// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
namespace session_diagnostics
{
using ClosingWriter = void (*)(void (*line)(const wchar_t*));
inline void SetClosingWriter(ClosingWriter) noexcept {}
}
