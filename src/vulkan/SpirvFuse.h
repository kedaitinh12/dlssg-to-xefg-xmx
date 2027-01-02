// A product that only one sum uses becomes part of that sum, a * b + c with one rounding. MFG Unlocker's translator did it with the files in xefg_mfg_programs\vulkan, and the
// compiler of a Direct3D driver is free to. dxil-spirv leaves both as they are, and XeFG's optical flow chooses between places that are nearly as good: another last digit is
// another place here and there, so the frames weren't the files' to the bit. Of two products in a sum it is the first
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xvk
{
// How many there were. What isn't SPIR-V stays as it is
inline size_t FuseProducts(std::vector<uint32_t>& code)
{
	constexpr uint32_t kHead = 5, kName = 5, kImport = 11, kExtended = 12, kMemoryModel = 14, kFunction = 54, kDecorate = 71, kExtract = 81, kNegate = 127, kAdd = 129, kSubtract = 131,
					   kMultiply = 133, kFma = 50;
	if (code.size() < kHead || code[0] != 0x07230203u)
		return 0;
	std::unordered_map<uint32_t, size_t> products; // where each one is
	std::unordered_map<uint32_t, uint32_t> uses;
	uint32_t extended = 0;
	bool inside = false;
	for (size_t i = kHead; i < code.size();)
	{
		const uint32_t op = code[i] & 0xFFFFu, words = code[i] >> 16;
		if (words == 0 || words > code.size() - i)
			return 0;
		inside |= op == kFunction;
		if (op == kImport && words == 6 && code[i + 2] == 0x4C534C47u && code[i + 3] == 0x6474732Eu) // "GLSL.std.450"
			extended = code[i + 1];
		if (op == kMultiply && words == 5)
			products[code[i + 2]] = i;
		// The numbers that aren't ids: which part is taken, and which of the extended instructions it is. The few others are small, and at worst a product looks used
		if (inside)
			for (uint32_t w = 1; w < (op == kExtract ? 4u : words); ++w)
				if (!(op == kExtended && w == 4))
					++uses[code[i + w]];
		i += words;
	}
	const auto alone = [&](uint32_t id) { const auto at = products.find(id); return at != products.end() && uses[id] == 2 ? at->second : size_t{ 0 }; }; // it itself, and the sum
	std::unordered_set<uint32_t> gone;
	std::unordered_map<size_t, uint32_t> sums; // with the word that has the product
	for (size_t i = kHead; i < code.size(); i += code[i] >> 16)
		if (const uint32_t op = code[i] & 0xFFFFu; (op == kAdd || op == kSubtract) && (code[i] >> 16) == 5)
			for (const uint32_t w : { 3u, 4u })
				if (alone(code[i + w]))
				{
					gone.insert(code[i + w]);
					sums[i] = w;
					break;
				}
	if (sums.empty())
		return 0;

	std::vector<uint32_t> made(code.begin(), code.begin() + kHead);
	made.reserve(code.size() + sums.size() * 4);
	const auto fresh = [&] { return made[3]++; };
	const bool imports = extended == 0;
	if (imports)
		extended = fresh();
	for (size_t i = kHead; i < code.size();)
	{
		const uint32_t op = code[i] & 0xFFFFu, words = code[i] >> 16;
		const size_t at = i;
		i += words;
		if (imports && op == kMemoryModel)
			made.insert(made.end(), { 6u << 16 | kImport, extended, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u });
		if (((op == kName || op == kDecorate) && gone.count(code[at + 1])) || (op == kMultiply && gone.count(code[at + 2])))
			continue;
		const auto sum = sums.find(at);
		if (sum == sums.end())
		{
			made.insert(made.end(), code.begin() + at, code.begin() + i);
			continue;
		}
		const uint32_t type = code[at + 1];
		const size_t product = products[code[at + sum->second]];
		uint32_t a = code[product + 3], c = code[at + 7 - sum->second];
		const uint32_t b = code[product + 4];
		if (op == kSubtract)
		{
			uint32_t& turned = sum->second == 3 ? c : a; // a * b - c, or c - a * b
			const uint32_t id = fresh();
			made.insert(made.end(), { 4u << 16 | kNegate, type, id, turned });
			turned = id;
		}
		made.insert(made.end(), { 8u << 16 | kExtended, type, code[at + 2], extended, kFma, a, b, c });
	}
	code = std::move(made);
	return sums.size();
}
} // namespace xvk
