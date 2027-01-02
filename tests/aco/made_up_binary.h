#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// A binary as AMD's Vulkan driver would make it of one of the shells (tools/aco/MakeShells.py), after what LLPC, AMD's compiler, is known to write
#include "../../src/MfgPort/Aco/AcoPalBinary.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace
{
using namespace std;
namespace pal = xefg_aco::pal;
using Bytes = vector<uint8_t>;

// As the driver would compile one of the shells. older: with the registers by number, too
Bytes Driver(uint32_t flags, const vector<uint32_t>& userData, uint32_t shared, bool older = false)
{
	const auto map = [](initializer_list<pair<const char*, pal::Value>> all) {
		pal::Value v;
		v.kind = pal::Value::Kind::Map;
		for (const auto& [key, value] : all) v.Set(key, value);
		return v;
	};
	const auto list = [](vector<pal::Value> all) { pal::Value v; v.kind = pal::Value::Kind::Array, v.items = move(all); return v; };
	const auto of = [](uint64_t n) { return pal::Value::Of(n); };
	const auto is = [](bool b) { return pal::Value::Is(b); };
	vector<pal::Value> registers{ of(0x10000000) };
	for (const uint32_t n : userData) registers.push_back(of(n));
	registers.resize(32, of(pal::kNone));
	const auto stage = map({ { ".entry_point_symbol", pal::Value::Named("_amdgpu_cs_main") }, { ".lds_size", of(shared) }, { ".sgpr_count", of(16) }, { ".vgpr_count", of(4) },
		{ ".vgpr_count_max", of(256) }, { ".float_mode", of(0xC0) }, { ".user_data_reg_map", list(registers) }, { ".user_sgprs", of(registers.size()) }, { ".wgp_mode", is(false) },
		{ ".scratch_en", is(false) }, { ".a_new_one", list({ of(300), of(70000), of(5000000000ull), pal::Value{} }) } });
	auto pipeline = map({ { ".api", pal::Value::Named("Vulkan") }, { ".compute_registers", map({ { ".tgid_x_en", is(true) }, { ".tgid_y_en", is(false) } }) },
		{ ".hardware_stages", map({ { ".cs", stage } }) }, { ".spill_threshold", of(65535) }, { ".user_data_limit", of(3) },
		{ ".name_that_takes_more_than_thirty_two_characters", pal::Value::Named(string(40, 'x')) } });
	if (older)
	{
		pal::Value numbered;
		numbered.kind = pal::Value::Kind::Map;
		for (const uint32_t n : { 0x2E07u, 0x2E40u, 0x2E41u, 0x2E4Fu, 0x2E50u }) numbered.items.push_back(of(n)), numbered.items.push_back(of(7));
		pipeline.Set(".registers", numbered);
	}
	const Bytes code(128, 0xBF), note{ 4, 0, 0, 0, 4, 0, 0, 0, 11, 0, 0, 0, 'A', 'M', 'D', 0, 1, 2, 3, 4 };
	return pal::Save(flags, code, note, map({ { "amdpal.pipelines", list({ pipeline }) }, { "amdpal.version", list({ of(3), of(8) }) } }), "_amdgpu_cs_main");
}
} // namespace
