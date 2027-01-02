// The step of src/vulkan/SpirvFuse.h: which products become part of a sum, and that what is left is the same shader
#include "vulkan/SpirvFuse.h"

#include <cstdio>
#include <cstring>
#include <map>

namespace
{
int failures = 0;
#define CHECK(x) ((x) ? void() : (void)(++failures, std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x)))

using Code = std::vector<uint32_t>;
enum : uint32_t { kNegate = 127, kAdd = 129, kSubtract = 131, kMultiply = 133 };

// A function over the floats 1 to 4 (ids 11 to 14), of type 10. Results are ids from 20 on
struct Shader
{
	Code code{ 0x07230203u, 0x00010300u, 0u, 40u, 0u };
	explicit Shader(bool imports)
	{
		Put(17, { 1 });
		if (imports)
			Put(11, { 9, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u });
		Put(14, { 0, 1 });
	}
	void Put(uint32_t op, std::initializer_list<uint32_t> words)
	{
		code.push_back(static_cast<uint32_t>(words.size() + 1) << 16 | op);
		code.insert(code.end(), words);
	}
	void Exact(uint32_t id) { Put(71, { id, 42 }); }
	void Begin() { Put(54, { 2, 3, 0, 4 }); }
	void Math(uint32_t op, uint32_t id, uint32_t a, uint32_t b) { Put(op, { 10, id, a, b }); }
	void Keep(uint32_t id) { Put(62, { 8, id }); } // a store: one more use
};

struct Result
{
	std::map<uint32_t, double> values;
	int sums = 0, products = 0, exact = 0, imports = 0;
	bool whole = true;
};

// What the function gives, where a product in a sum is told from one that is rounded first
Result Run(const Code& code)
{
	Result r;
	r.values = { { 11, 1.1 }, { 12, 2.3 }, { 13, 3.7 }, { 14, 4.9 } };
	std::map<uint32_t, int> defined;
	const auto at = [&](uint32_t id) { const auto v = r.values.find(id); r.whole &= v != r.values.end() && id < code[3]; return v == r.values.end() ? 0.0 : v->second; };
	size_t i = 5;
	for (; i < code.size() && code[i] >> 16; i += code[i] >> 16)
	{
		const uint32_t* w = &code[i];
		switch (w[0] & 0xFFFFu)
		{
		case 11: ++r.imports; break;
		case 71: ++r.exact; break;
		case kNegate: r.values[w[2]] = -at(w[3]); break;
		case kAdd: r.values[w[2]] = at(w[3]) + at(w[4]); break;
		case kSubtract: r.values[w[2]] = at(w[3]) - at(w[4]); break;
		case kMultiply: r.values[w[2]] = at(w[3]) * at(w[4]); ++r.products; break;
		case 12: r.whole &= w[4] == 50 && r.imports == 1; r.values[w[2]] = at(w[5]) * at(w[6]) + at(w[7]); ++r.sums; break;
		default: break;
		}
		if (const uint32_t op = w[0] & 0xFFFFu; op == 12 || (op >= kNegate && op <= kMultiply))
			r.whole &= ++defined[w[2]] == 1;
	}
	r.whole &= i == code.size();
	return r;
}
bool Near(double a, double b) { return a - b < 1e-12 && b - a < 1e-12; }
} // namespace

int main()
{
	for (const bool imports : { true, false })
	{
		Shader s(imports);
		for (const uint32_t id : { 20u, 21u, 22u, 23u })
			s.Exact(id);
		s.Begin();
		s.Math(kMultiply, 20, 11, 12);
		s.Math(kAdd, 21, 20, 13); // a * b + c
		s.Math(kMultiply, 22, 21, 14);
		s.Math(kSubtract, 23, 13, 22); // c - a * b
		s.Math(kMultiply, 24, 23, 11);
		s.Math(kSubtract, 25, 24, 12); // a * b - c
		s.Math(kMultiply, 26, 25, 11);
		s.Math(kMultiply, 27, 25, 12);
		s.Math(kAdd, 28, 27, 26); // two products: the first of them, not the one that is made first
		s.Math(kMultiply, 29, 28, 28);
		s.Math(kAdd, 30, 29, 11);
		s.Math(kAdd, 31, 29, 12); // used twice
		s.Keep(30), s.Keep(31);
		const Result was = Run(s.code);
		Code code = s.code;
		CHECK(xvk::FuseProducts(code) == 4);
		const Result is = Run(code);
		CHECK(is.whole && is.sums == 4 && is.products == 2 && is.imports == 1 && is.exact == 2); // 26 and 29 are left, 21 and 23 keep their decorations
		for (const uint32_t id : { 21u, 23u, 25u, 26u, 28u, 29u, 30u, 31u })
			CHECK(is.values.count(id) && Near(is.values.at(id), was.values.at(id)));
		CHECK(!is.values.count(20) && !is.values.count(27));
		const Code once = code;
		CHECK(xvk::FuseProducts(code) == 0 && code == once); // nothing is left to do
	}
	{
		Shader s(false); // nothing to do: not a word changes, and nothing is imported
		s.Begin();
		s.Math(kMultiply, 20, 11, 12);
		s.Keep(20);
		s.Math(kAdd, 21, 20, 13);
		Code code = s.code;
		CHECK(xvk::FuseProducts(code) == 0 && code == s.code);
	}
	for (Code bad : { Code{}, Code{ 1, 2, 3 }, Code{ 0x07230203u, 0, 0, 9, 0, 0 }, Code{ 0x07230203u, 0, 0, 9, 0, 9u << 16 | 133u, 1 }, Code{ 7, 0, 0, 9, 0, 5u << 16 | 133u, 1, 2, 3, 4 } })
	{
		const Code was = bad;
		CHECK(xvk::FuseProducts(bad) == 0 && bad == was);
	}
	std::printf("products in sums: %d failed\n", failures);
	return failures != 0;
}
