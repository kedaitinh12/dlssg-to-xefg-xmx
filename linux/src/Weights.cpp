#include "Weights.h"
#include "PortableExecutable.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <optional>

using namespace Weights;
using namespace PortableExecutable;

// The weights are plain bytes in the dll's data. The biases and scales are in its code: what fills its table of layers writes them to
// the stack byte by byte, "mov byte [rsp + offset], value" for each. After a layer's scales and biases comes the address of its weights
// and then its other parameters. Every build seen (1.3.1.68, 1.3.1.78, 1.3.4.95) has that, each in other places, and most
// numbers twice: model 17 is the same network
namespace
{
	enum class Kind
	{
		Flow,     // integers for scales
		FlowHead, // the same, but without a scale for negative sums
		Float,
	};

	struct Expected
	{
		const char* name;
		Kind kind;
		uint32_t inputs, outputs, taps;
		uint64_t weights, scales, biases; // HashOf them, scales 0: none
		uint64_t words = 0; // of the flow nets' positive scale and shift
	};

	constexpr Expected Layers[LayerCount] = {
		{ "coarse net 0", Kind::Flow, 3, 112, 9, 0xE2E45AA71F0169D0, 0xEDDBD374350BCDA5, 0x65A4037833302B61, 0xC6F0858AA11E1D88 },
		{ "coarse net 1", Kind::Flow, 112, 224, 9, 0x249ACDA7FE627F07, 0x369CC8683B17A5D5, 0x0D6DEFF413FAC765, 0x00482D491345DCE1 },
		{ "coarse net 2", Kind::Flow, 224, 224, 9, 0xB900C498A7590526, 0xA2DDB5DFCE15E6B1, 0xA17C8EDD7556C386, 0x2F1E5DB137C397F5 },
		{ "coarse net 3", Kind::Flow, 224, 224, 9, 0x1D3E6EAB02045567, 0x523A477BA2D99A64, 0xD24B382D042903B3, 0x3A6CDBAE19299316 },
		{ "coarse net 4", Kind::Flow, 224, 224, 9, 0x47F1F3EDB5196758, 0x4A07F3C1E4219ED6, 0x8EC48A050467146F, 0x55B2CF613AB646F0 },
		{ "coarse net 5", Kind::Flow, 224, 224, 9, 0x6D49A3231D678999, 0x6C053F30D3B4AC78, 0x834300F9FD64B8D9, 0x5A5A3F56BA2F851F },
		{ "coarse net 6", Kind::Flow, 224, 224, 9, 0x95ACC5D8721CF584, 0x4E949448D2CCC5DB, 0x13D0E6E50F418DAD, 0x34F6A90A5352A366 },
		{ "coarse net 7", Kind::Flow, 224, 224, 9, 0xFB2EDCA816F9B5F1, 0xCDB47429808F2AD1, 0x3CD0F0D6BD30CE2D, 0xBF12CA0E4EB1D22C },
		{ "coarse net's head", Kind::FlowHead, 224, 20, 1, 0x20D9134E0F5C5F23, 0, 0xE02EFAAD1AB84CE7, 0x15094561B24CB15D },
		{ "refinement net 0", Kind::Flow, 8, 32, 9, 0x954EB8320E80BA81, 0x3076E2D8EDE31005, 0xBF957C1260623793, 0xFFBF57386AFD65F1 },
		{ "refinement net 1", Kind::Flow, 32, 64, 9, 0xBE04392F3BF227C2, 0x740A591BAFBECEC6, 0xBB3DA954C262FA0F, 0x901D6A63DEAF37B6 },
		{ "refinement net 2", Kind::Flow, 64, 64, 9, 0x142B4B4C696945AF, 0x97B528D60D731CFE, 0x172AC37E12285E96, 0x165F2218EE511F29 },
		{ "refinement net 3", Kind::Flow, 64, 64, 9, 0xFA81815E7057CE11, 0x963D26B1415F36E6, 0xE9D58B262903EC88, 0x74918A131F0D494B },
		{ "refinement net 4", Kind::Flow, 64, 64, 9, 0x99E057E14F51DFA7, 0x56F4F0B5FF0BC82A, 0x379BC1C3D81062F5, 0x1AC261788256DD6C },
		{ "refinement net 5", Kind::Flow, 64, 64, 9, 0x8B4A70096526D061, 0xC0ADEFD3B016D4D8, 0xDBD440D58A67258C, 0x3A6CDBAE19299316 },
		{ "refinement net 6", Kind::Flow, 64, 64, 9, 0x0908BC4C03E5C7A9, 0x7FD2FD77FE4ED837, 0xB9D0D743AD424A61, 0xFFBF57386AFD65F1 },
		{ "refinement net 7", Kind::Flow, 64, 64, 9, 0x99FEEE49AC17C67D, 0x28E9041F9561D08D, 0xC5E9A0612E79082F, 0xBF9BA01EF6FA491C },
		{ "refinement net's head", Kind::FlowHead, 64, 20, 1, 0x6B40C9BF73F4E82C, 0, 0xBAD0BD80F754548C, 0x5AA02BF45844BFB0 },
		{ "stem", Kind::Float, 19, 16, 4, 0x77D7570B6797E77E, 0x870862E8665758A3, 0x85AF396983A2D44E },
		{ "U-Net 0", Kind::Float, 16, 16, 9, 0x5D39BB6527CC4714, 0xCBE7D39D75F2E466, 0xAD5A779D531FF2AC },
		{ "U-Net 1", Kind::Float, 16, 32, 9, 0x93B1D5879C8E9711, 0x7C46EC2170AB6C68, 0x5A0E4E0C6C2ADE82 },
		{ "U-Net 2", Kind::Float, 32, 64, 9, 0x3A8799E1B44ED2AE, 0x13D1A7BAA00E8463, 0x6B9C7A1B1479B692 },
		{ "U-Net 3", Kind::Float, 64, 128, 9, 0x2E287F8BFBB423A2, 0x4F4E62D891F72006, 0x2D47DE51F43E897E },
		{ "U-Net 4", Kind::Float, 128, 64, 9, 0x383B55D9D2A8D02A, 0x9F90B8040FDA1DA0, 0x02280FA035425358 },
		{ "U-Net 5", Kind::Float, 64, 64, 9, 0x474C6CBE217BA5EB, 0x9F2F0BE6121B4468, 0xA273A3D617BD20E5 },
		{ "U-Net 6", Kind::Float, 64, 32, 9, 0x1C0F887CBA44C5E9, 0x9423CB1142F04D2B, 0xFC537C6A150476E2 },
		{ "U-Net 7", Kind::Float, 32, 32, 9, 0xD8388E3476FF1511, 0x785F5FAA191292AA, 0x00543BE3C690EA8E },
		{ "U-Net 8", Kind::Float, 32, 16, 9, 0xFA3E4CAE0A49DCAB, 0x9E5CDABFDC9663F5, 0x588238FF8A288428 },
		{ "U-Net 9", Kind::Float, 16, 16, 9, 0x776819D9EA8AA749, 0x28134E29247A1ADC, 0x1CCA0E83EC78BF32 },
		{ "U-Net 10", Kind::Float, 16, 16, 9, 0x2833807224E9CB9B, 0x14787A2F487EF15C, 0x59E96D18205B232A },
		{ "U-Net 11", Kind::Float, 16, 16, 9, 0xBB35628DF8372653, 0xE940AB5BB8A28C7A, 0x56DC2808C0C4150F },
		{ "blend", Kind::Float, 16, 20, 1, 0xA52CAAC262C94F93, 0x7743F431267902AE, 0x0E55E0393E1BE47A },
	};
	constexpr uint64_t DitherHash = 0xE236D835536932C2;

	// Changes with any one byte, and can be moved on over the data (FindBlock)
	constexpr uint64_t HashFactor = 0x100000001B3;

	uint64_t HashOf(Bytes bytes)
	{
		uint64_t hash = 0;
		for (const uint8_t byte : bytes)
			hash = hash * HashFactor + byte + 1;
		return hash;
	}

	// Where a block of this size and hash is in data
	std::optional<size_t> FindBlock(Bytes data, size_t size, uint64_t wanted)
	{
		if (data.size() < size)
			return std::nullopt;

		uint64_t hash = HashOf(data.first(size)), leaving = 1;
		for (size_t i = 0; i < size; i++)
			leaving *= HashFactor;

		for (size_t at = 0;; at++)
		{
			if (hash == wanted)
				return at;
			if (at + size >= data.size())
				return std::nullopt;
			hash = hash * HashFactor + data[at + size] + 1 - (data[at] + uint64_t(1)) * leaving;
		}
	}

	// An array that code writes to the stack byte by byte
	struct Table
	{
		size_t end; // of the code, in the section
		std::vector<uint8_t> bytes;
	};

	std::vector<Table> TablesIn(Bytes code)
	{
		// mov byte [rsp + offset], value: these three bytes, the offset, the value
		constexpr uint8_t Move[] = { 0xC6, 0x84, 0x24 };
		constexpr size_t MoveSize = 8, Smallest = 16;
		std::vector<Table> tables;

		const auto isMove = [&](size_t at) { return at + MoveSize <= code.size() && memcmp(&code[at], Move, sizeof(Move)) == 0; };

		for (size_t at = 0; at + MoveSize <= code.size();)
		{
			if (!isMove(at))
			{
				at++;
				continue;
			}

			Table table;
			for (const auto first = ReadAt<uint32_t>(code, at + 3);
				isMove(at) && ReadAt<uint32_t>(code, at + 3) == first + uint32_t(table.bytes.size()); at += MoveSize)
				table.bytes.push_back(code[at + 7]);

			table.end = at;
			if (table.bytes.size() >= Smallest)
				tables.push_back(std::move(table));
		}

		return tables;
	}

	// value of the first "mov dword [rsp + offset], value" in code
	std::optional<int32_t> StackWord(Bytes code, uint32_t offset)
	{
		for (size_t at = 0; at + 11 <= code.size();)
		{
			uint32_t to;
			size_t value;

			if (code[at] == 0xC7 && code[at + 1] == 0x44 && code[at + 2] == 0x24)
				to = code[at + 3], value = at + 4;
			else if (code[at] == 0xC7 && code[at + 1] == 0x84 && code[at + 2] == 0x24)
				to = ReadAt<uint32_t>(code, at + 3), value = at + 7;
			else
			{
				at++;
				continue;
			}

			if (to == offset)
				return ReadAt<int32_t>(code, value);
			at = value + 4;
		}

		return std::nullopt;
	}

	// A layer as it is in the file
	struct Found
	{
		Bytes weights; // [output][input][tap]
		Bytes scales;  // int16 or float, empty in the heads
		Bytes biases;  // int32 or float
		Bytes code;    // where its parameters are
	};

	std::optional<Found> FindLayer(Bytes file, const std::vector<Section>& sections, const Section& codeSection,
		const std::vector<Table>& tables, const Expected& layer)
	{
		constexpr uint8_t Lea[] = { 0x48, 0x8D, 0x15 }; // lea rdx, [the next instruction + 32 bits]
		constexpr size_t LeaSize = 7, Near = 512;
		const Bytes code = file.subspan(codeSection.offset, codeSection.size);

		for (size_t i = 0; i < tables.size(); i++)
		{
			const Bytes biases = tables[i].bytes;

			if (biases.size() != layer.outputs * 4 || HashOf(biases) != layer.biases)
				continue;

			// The table right before
			Bytes scales;
			if (layer.scales)
			{
				if (i == 0)
					continue;
				scales = tables[i - 1].bytes;
				if (scales.size() != layer.outputs * (layer.kind == Kind::Float ? 4 : 2) || HashOf(scales) != layer.scales)
					continue;
			}

			const Bytes after = code.subspan(tables[i].end, (std::min)(Near, code.size() - tables[i].end));
			const auto lea = std::ranges::search(after, Lea).begin() - after.begin();
			if (lea + LeaSize > after.size())
				continue;

			const size_t at = tables[i].end + lea;
			const int64_t address = int64_t(codeSection.address) + at + LeaSize + ReadAt<int32_t>(code, at + sizeof(Lea));
			const size_t size = size_t(layer.inputs) * layer.outputs * layer.taps;

			if (const Bytes weights = At(file, sections, address, size); !weights.empty() && HashOf(weights) == layer.weights)
				return Found{ weights, scales, biases, code.subspan(at, (std::min)(Near, code.size() - at)) };
		}

		return std::nullopt;
	}

	// false if the parameters aren't what is expected
	bool Convert(const Found& found, const Expected& layer, bool minus128, Numbers& numbers)
	{
		// The stack offsets the parameters are written to
		constexpr uint32_t Positive = 0x58, Shift = 0x60, NegativeShift = 0x68, LimitBits = 0x70, Inputs = 0x78, Outputs = 0x80;
		const bool isStem = layer.taps == 4;

		if (StackWord(found.code, Inputs) != int32_t(layer.inputs * (isStem ? 4 : 1)) || StackWord(found.code, Outputs) != int32_t(layer.outputs))
			return false;

		// The stem has a 20th input that is always 0. XeFG gives it weights by mistake, each output the ones that the next output has for
		// input 0. The bias below takes them out again but for float rounding, so they stay for the same bits
		numbers.inputs = layer.inputs + (isStem ? 1 : 0);
		numbers.outputs = layer.outputs;
		numbers.taps = layer.taps;
		numbers.weights.assign(size_t(layer.outputs) * layer.taps * numbers.inputs, 0);
		numbers.scales.assign(layer.outputs, 0);
		numbers.biases.assign(layer.outputs, 0);

		const auto from = [&](uint32_t output, uint32_t input, uint32_t tap)
			{ return int8_t(found.weights[(size_t(output) * layer.inputs + input) * layer.taps + tap]); };

		for (uint32_t output = 0; output < layer.outputs; output++)
		{
			int32_t sum = 0;
			auto to = numbers.weights.begin() + ptrdiff_t(output) * layer.taps * numbers.inputs;

			for (uint32_t tap = 0; tap < layer.taps; tap++)
				for (uint32_t input = 0; input < numbers.inputs; input++, to++)
				{
					if (input < layer.inputs)
						*to = from(output, input, tap);
					else if (output + 1 < layer.outputs)
						*to = from(output + 1, 0, tap);
					sum += *to;
				}

			uint32_t& scale = numbers.scales[output];
			uint32_t& bias = numbers.biases[output];
			bias = ReadAt<uint32_t>(found.biases, size_t(output) * 4);

			if (layer.kind == Kind::Flow)
				scale = uint32_t(int32_t(ReadAt<int16_t>(found.scales, size_t(output) * 2)));
			else if (layer.kind == Kind::Float)
				scale = ReadAt<uint32_t>(found.scales, size_t(output) * 4);

			if (!minus128)
				continue;

			// The shader takes 128 from each input. Rounded twice, as XeFG has it
			volatile float product = std::bit_cast<float>(scale) * float(sum * 128);
			bias = std::bit_cast<uint32_t>(std::bit_cast<float>(bias) + product);
		}

		if (layer.kind == Kind::Float)
			return true;

		numbers.positive = StackWord(found.code, Positive).value_or(0);
		numbers.shift = StackWord(found.code, Shift).value_or(0);

		// The shaders take the limit of the sums and the shift of the negative ones from the shift
		const int32_t words[] = { numbers.positive, numbers.shift };
		return HashOf({ reinterpret_cast<const uint8_t*>(words), sizeof(words) }) == layer.words &&
			StackWord(found.code, LimitBits) == 32 - numbers.shift &&
			(layer.kind == Kind::FlowHead || StackWord(found.code, NegativeShift) == numbers.shift);
	}
} // namespace

std::optional<Network> Weights::Read(Bytes file, std::string& error)
{
	const auto sections = Sections(file);
	if (!sections)
	{
		error = "not a 64-bit dll, or a part of one";
		return std::nullopt;
	}

	Network network;
	std::array<bool, LayerCount> done{};
	bool dithered = false;

	for (const auto& section : *sections)
	{
		const Bytes bytes = file.subspan(section.offset, section.size);

		if (section.code)
		{
			const auto tables = TablesIn(bytes);

			for (uint32_t i = 0; i < LayerCount; i++)
			{
				if (done[i])
					continue;
				if (const auto found = FindLayer(file, *sections, section, tables, Layers[i]))
					done[i] = Convert(*found, Layers[i], i == Stem || i == UNet0, network.layers[i]);
			}
		}
		else if (!dithered)
		{
			if (const auto at = FindBlock(bytes, network.dither.size(), DitherHash))
			{
				std::copy_n(bytes.begin() + ptrdiff_t(*at), network.dither.size(), network.dither.begin());
				dithered = true;
			}
		}
	}

	for (uint32_t i = 0; i < LayerCount; i++)
		if (!done[i])
		{
			error = std::format("the network's layer \"{}\" isn't in it", Layers[i].name);
			return std::nullopt;
		}

	if (!dithered)
	{
		error = "the stem's dither isn't in it";
		return std::nullopt;
	}

	return network;
}
