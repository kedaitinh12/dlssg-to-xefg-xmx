#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Reads the compiled shaders of the delta_fg folder. A file counts only with the SHA-256 that manifest.json has for it.

#include "Sha256.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace delta_fg_payload
{

inline std::string Sha256Hex(const uint8_t* data, size_t len) noexcept
{
	sha256_util::Digest digest{};
	return sha256_util::Compute(data, len, digest) ? sha256_util::LowerHex(digest) : std::string{};
}

inline bool ReadBinaryFile(const std::filesystem::path& path, std::vector<uint8_t>& out) noexcept
{
	std::ifstream in(path, std::ios::binary | std::ios::ate);
	if (!in) return false;
	const auto sz = in.tellg();
	if (sz <= 0) return false;
	out.resize(static_cast<size_t>(sz));
	in.seekg(0, std::ios::beg);
	return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

inline bool ReadManifest(const std::filesystem::path& dir, std::string& out) noexcept
{
	std::ifstream in(dir / "manifest.json");
	if (!in) return false;
	std::ostringstream ss;
	ss << in.rdbuf();
	out = ss.str();
	return true;
}

// key: the entry's name in the manifest, whose dxil_sha256 is the first one after it
inline bool ReadVerifiedDxil(const std::string& manifest, const std::filesystem::path& dir, const std::string& key,
	const std::string& file, std::vector<uint8_t>& out) noexcept
{
	const auto kPos = manifest.find("\"" + key + "\"");
	if (kPos == std::string::npos) return false;
	const auto sPos = manifest.find(R"("dxil_sha256": ")", kPos);
	if (sPos == std::string::npos) return false;
	const auto qStart = sPos + 16;
	const auto qEnd = manifest.find('"', qStart);
	if (qEnd == std::string::npos || qEnd - qStart != 64u) return false;
	const std::string expected = manifest.substr(qStart, 64u);
	if (!ReadBinaryFile(dir / file, out)) return false;
	const std::string actual = Sha256Hex(out.data(), out.size());
	return !actual.empty() && actual == expected;
}

} // namespace delta_fg_payload
