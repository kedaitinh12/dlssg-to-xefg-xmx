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
// numbers twice: model 17 is model 18's network for XMX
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
		Layer layer;
		const char* name;
		Kind kind;
		uint32_t inputs, outputs, taps;
		uint64_t weights, scales, biases; // HashOf them, scales 0: none
		uint64_t words = 0; // of the flow nets' positive scale and shift
	};

	constexpr Expected DefaultLayers[] = {
		{ CoarseIn, "coarse net 0", Kind::Flow, 3, 112, 9, 0xE2E45AA71F0169D0, 0xEDDBD374350BCDA5, 0x65A4037833302B61, 0xC6F0858AA11E1D88 },
		{ CoarseDown, "coarse net 1", Kind::Flow, 112, 224, 9, 0x249ACDA7FE627F07, 0x369CC8683B17A5D5, 0x0D6DEFF413FAC765, 0x00482D491345DCE1 },
		{ Coarse1, "coarse net 2", Kind::Flow, 224, 224, 9, 0xB900C498A7590526, 0xA2DDB5DFCE15E6B1, 0xA17C8EDD7556C386, 0x2F1E5DB137C397F5 },
		{ Coarse2, "coarse net 3", Kind::Flow, 224, 224, 9, 0x1D3E6EAB02045567, 0x523A477BA2D99A64, 0xD24B382D042903B3, 0x3A6CDBAE19299316 },
		{ Coarse3, "coarse net 4", Kind::Flow, 224, 224, 9, 0x47F1F3EDB5196758, 0x4A07F3C1E4219ED6, 0x8EC48A050467146F, 0x55B2CF613AB646F0 },
		{ Coarse4, "coarse net 5", Kind::Flow, 224, 224, 9, 0x6D49A3231D678999, 0x6C053F30D3B4AC78, 0x834300F9FD64B8D9, 0x5A5A3F56BA2F851F },
		{ Coarse5, "coarse net 6", Kind::Flow, 224, 224, 9, 0x95ACC5D8721CF584, 0x4E949448D2CCC5DB, 0x13D0E6E50F418DAD, 0x34F6A90A5352A366 },
		{ Coarse6, "coarse net 7", Kind::Flow, 224, 224, 9, 0xFB2EDCA816F9B5F1, 0xCDB47429808F2AD1, 0x3CD0F0D6BD30CE2D, 0xBF12CA0E4EB1D22C },
		{ CoarseHead, "coarse net's head", Kind::FlowHead, 224, 20, 1, 0x20D9134E0F5C5F23, 0, 0xE02EFAAD1AB84CE7, 0x15094561B24CB15D },
		{ RefineIn, "refinement net 0", Kind::Flow, 8, 32, 9, 0x954EB8320E80BA81, 0x3076E2D8EDE31005, 0xBF957C1260623793, 0xFFBF57386AFD65F1 },
		{ RefineDown, "refinement net 1", Kind::Flow, 32, 64, 9, 0xBE04392F3BF227C2, 0x740A591BAFBECEC6, 0xBB3DA954C262FA0F, 0x901D6A63DEAF37B6 },
		{ Refine1, "refinement net 2", Kind::Flow, 64, 64, 9, 0x142B4B4C696945AF, 0x97B528D60D731CFE, 0x172AC37E12285E96, 0x165F2218EE511F29 },
		{ Refine2, "refinement net 3", Kind::Flow, 64, 64, 9, 0xFA81815E7057CE11, 0x963D26B1415F36E6, 0xE9D58B262903EC88, 0x74918A131F0D494B },
		{ Refine3, "refinement net 4", Kind::Flow, 64, 64, 9, 0x99E057E14F51DFA7, 0x56F4F0B5FF0BC82A, 0x379BC1C3D81062F5, 0x1AC261788256DD6C },
		{ Refine4, "refinement net 5", Kind::Flow, 64, 64, 9, 0x8B4A70096526D061, 0xC0ADEFD3B016D4D8, 0xDBD440D58A67258C, 0x3A6CDBAE19299316 },
		{ Refine5, "refinement net 6", Kind::Flow, 64, 64, 9, 0x0908BC4C03E5C7A9, 0x7FD2FD77FE4ED837, 0xB9D0D743AD424A61, 0xFFBF57386AFD65F1 },
		{ Refine6, "refinement net 7", Kind::Flow, 64, 64, 9, 0x99FEEE49AC17C67D, 0x28E9041F9561D08D, 0xC5E9A0612E79082F, 0xBF9BA01EF6FA491C },
		{ RefineHead, "refinement net's head", Kind::FlowHead, 64, 20, 1, 0x6B40C9BF73F4E82C, 0, 0xBAD0BD80F754548C, 0x5AA02BF45844BFB0 },
		{ Stem, "stem", Kind::Float, 19, 16, 4, 0x77D7570B6797E77E, 0x870862E8665758A3, 0x85AF396983A2D44E },
		{ UNet0, "U-Net 0", Kind::Float, 16, 16, 9, 0x5D39BB6527CC4714, 0xCBE7D39D75F2E466, 0xAD5A779D531FF2AC },
		{ UNet1, "U-Net 1", Kind::Float, 16, 32, 9, 0x93B1D5879C8E9711, 0x7C46EC2170AB6C68, 0x5A0E4E0C6C2ADE82 },
		{ UNet2, "U-Net 2", Kind::Float, 32, 64, 9, 0x3A8799E1B44ED2AE, 0x13D1A7BAA00E8463, 0x6B9C7A1B1479B692 },
		{ UNet3, "U-Net 3", Kind::Float, 64, 128, 9, 0x2E287F8BFBB423A2, 0x4F4E62D891F72006, 0x2D47DE51F43E897E },
		{ UNet4, "U-Net 4", Kind::Float, 128, 64, 9, 0x383B55D9D2A8D02A, 0x9F90B8040FDA1DA0, 0x02280FA035425358 },
		{ UNet5, "U-Net 5", Kind::Float, 64, 64, 9, 0x474C6CBE217BA5EB, 0x9F2F0BE6121B4468, 0xA273A3D617BD20E5 },
		{ UNet6, "U-Net 6", Kind::Float, 64, 32, 9, 0x1C0F887CBA44C5E9, 0x9423CB1142F04D2B, 0xFC537C6A150476E2 },
		{ UNet7, "U-Net 7", Kind::Float, 32, 32, 9, 0xD8388E3476FF1511, 0x785F5FAA191292AA, 0x00543BE3C690EA8E },
		{ UNet8, "U-Net 8", Kind::Float, 32, 16, 9, 0xFA3E4CAE0A49DCAB, 0x9E5CDABFDC9663F5, 0x588238FF8A288428 },
		{ UNet9, "U-Net 9", Kind::Float, 16, 16, 9, 0x776819D9EA8AA749, 0x28134E29247A1ADC, 0x1CCA0E83EC78BF32 },
		{ UNet10, "U-Net 10", Kind::Float, 16, 16, 9, 0x2833807224E9CB9B, 0x14787A2F487EF15C, 0x59E96D18205B232A },
		{ UNet11, "U-Net 11", Kind::Float, 16, 16, 9, 0xBB35628DF8372653, 0xE940AB5BB8A28C7A, 0x56DC2808C0C4150F },
		{ Blend, "blend", Kind::Float, 16, 20, 1, 0xA52CAAC262C94F93, 0x7743F431267902AE, 0x0E55E0393E1BE47A },
	};
	constexpr Expected MultiFrameLayers[] = {
		{ CoarseIn, "coarse net 0", Kind::Flow, 2, 112, 9, 0xF7225AB1CE5E676C, 0xA6484D42439F71F2, 0xA2472BA22AD67511, 0x4025F7C4E933BF25 },
		{ CoarseDown, "coarse net 1", Kind::Flow, 112, 224, 9, 0x04FBF7F8EC215116, 0xBC02E6442ABAD104, 0xA93A5F4E27E3C41C, 0x882467301BC12924 },
		{ Coarse1, "coarse net 2", Kind::Flow, 224, 224, 9, 0x5AB89263F6963467, 0x1667A8D98CB93B22, 0x44B3C923BD1BE3D0, 0xA2FE13ACE6C76CD1 },
		{ Coarse2, "coarse net 3", Kind::Flow, 224, 224, 9, 0x7D3038B374F4B0AF, 0x0B4A7CD7F34E82E2, 0x85811DB7ED122FD7, 0x8773EF63D9C7390B },
		{ Coarse3, "coarse net 4", Kind::Flow, 224, 224, 9, 0xF1573CCA16129EAA, 0x992A70D4F59B0CD3, 0x275FB40718C99555, 0xD76B6202CF42B19C },
		{ Coarse4, "coarse net 5", Kind::Flow, 224, 224, 9, 0xCF4909989D9BE46D, 0xBF7C2EBCABACD444, 0x26CEF7B20D5F5E83, 0xEEF537490975DF8B },
		{ Coarse5, "coarse net 6", Kind::Flow, 224, 224, 9, 0x3B69123E0691A44D, 0x17F44A6E72C745DF, 0xAC19FA36A03C63EF, 0x799A2E5DAD1D8541 },
		{ Coarse6, "coarse net 7", Kind::Flow, 224, 224, 9, 0x484DAC8935F3443A, 0x60604E4C1E83CD02, 0xD33DF9AED79BB3D5, 0xEEF537490975DF8B },
		{ Coarse7, "coarse net 8", Kind::Flow, 224, 224, 9, 0x30FDF807B5ACD6C8, 0x2CC2216DDF57D6F4, 0xDDB6C85200CB866B, 0x3EECA9E7FEF1581C },
		{ Coarse8, "coarse net 9", Kind::Flow, 224, 224, 9, 0x8F986815498BDE05, 0xFAA3A0BE64E2D860, 0x17B0F0EAF4C73A0E, 0xACD785B040A41AC4 },
		{ CoarseHead, "coarse net's head", Kind::FlowHead, 224, 12, 1, 0x7AE11FA79C6E9EBC, 0, 0x4CE1FBC033FED5FC, 0xEAFE3F1FCBF69175 },
		{ RefineIn, "refinement net 0", Kind::Flow, 5, 32, 9, 0xE993F439E3F8E173, 0xF8C5F6A144230905, 0x1EF0AFA71FA706DE, 0x0FD8FF5B8A8AFC3E },
		{ RefineDown, "refinement net 1", Kind::Flow, 32, 64, 9, 0xDA40809A56CE81CB, 0x744F120A7E5B74BF, 0x30EF2195E83AB105, 0x5AA02BF45844BFB0 },
		{ Refine1, "refinement net 2", Kind::Flow, 64, 64, 9, 0xEC9C1BAEEA1B6F48, 0x8CF1F5782C4B2A38, 0xC62EF2A2BC0C3F08, 0x6FEA1A1D9F940B1C },
		{ Refine2, "refinement net 3", Kind::Flow, 64, 64, 9, 0x8EA571A9C15CEA9C, 0x22EB93082442932F, 0xD4F926CDBC6320F1, 0xBFE18CBC950F83AD },
		{ Refine3, "refinement net 4", Kind::Flow, 64, 64, 9, 0x236FAAE94B8673B8, 0xE2C84B2DFEE844B5, 0x59967F6109F86313, 0x2A53338AF99BFCC9 },
		{ Refine4, "refinement net 5", Kind::Flow, 64, 64, 9, 0x991E084A3BCA32A6, 0xDB6A2A466617EFF5, 0x783F9E4BF0DBD5A1, 0x5FD071FA800674CF },
		{ Refine5, "refinement net 6", Kind::Flow, 64, 64, 9, 0x255F5094434CEB0A, 0x8C83B0B28D6E97A7, 0x3CB10A3C1F2BE578, 0xA71E69997099EEB5 },
		{ Refine6, "refinement net 7", Kind::Flow, 64, 64, 9, 0xF53FDF476B827930, 0x781BB0A5CB947F55, 0x18E0D43E28C8881D, 0xC488FCB21488C1DC },
		{ Refine7, "refinement net 8", Kind::Flow, 64, 64, 9, 0xA8B72072FC092007, 0x4CD7C8B028F796A8, 0x5D3613B168659687, 0xBC6857C2B7E93A21 },
		{ Refine8, "refinement net 9", Kind::Flow, 64, 64, 9, 0x92DBA7082BFEB2EA, 0x547C0C4B9AE86B2A, 0x73A230F22479970F, 0xE5452308FBEC6566 },
		{ RefineHead, "refinement net's head", Kind::FlowHead, 64, 12, 1, 0x775E59544CA33C6B, 0, 0xFAD36FBE83764D32, 0x6349A6F45D2CBE5B },
		{ Stem, "stem", Kind::Float, 20, 16, 4, 0xB744890999CEFB46, 0x7E3550A7D3A0D6AC, 0x500CBB9763EAB309 },
		{ UNet0, "U-Net 0", Kind::Float, 16, 16, 9, 0xAED764A6DF44141E, 0x1CAB911C69D0613D, 0x45E6B37C0CFF3842 },
		{ UNet1, "U-Net 1", Kind::Float, 16, 32, 9, 0x5086076F441F8B34, 0x2F6B44728A922CC1, 0x70AFD12139B7EA5B },
		{ UNet2, "U-Net 2", Kind::Float, 32, 64, 9, 0x3E7A4D01F6DA578D, 0x02EA420EB6365EC3, 0xA399ACBA45C3F52E },
		{ UNet3, "U-Net 3", Kind::Float, 64, 128, 9, 0x8A0A57CA4423BF9A, 0x19F1D957A17D1066, 0xD0DE5BDD12138F01 },
		{ UNet4, "U-Net 4", Kind::Float, 128, 64, 9, 0x456EED7119743967, 0x8CE9E3F6477E5A94, 0x64E76DF1312C49DC },
		{ UNet5, "U-Net 5", Kind::Float, 64, 64, 9, 0xED91925433950434, 0xCF36F89BACFB3742, 0x205322495327461E },
		{ UNet6, "U-Net 6", Kind::Float, 64, 32, 9, 0x976098878CBDBDAA, 0x9D02FF2CFF94938F, 0xCA8FB5BA6159D83C },
		{ UNet7, "U-Net 7", Kind::Float, 32, 32, 9, 0x13DA8F796BC13F4F, 0x4DBB6E17C09ADCD7, 0x3E0391F37862DBD5 },
		{ UNet8, "U-Net 8", Kind::Float, 32, 16, 9, 0xDB29D0443B16C9D0, 0xB8CC69A63AA63EED, 0xB057E65101A6A772 },
		{ UNet9, "U-Net 9", Kind::Float, 16, 16, 9, 0xD36939471A7CE52B, 0x606D781461E6412D, 0x0BA883FF84535F41 },
		{ UNet10, "U-Net 10", Kind::Float, 16, 16, 9, 0xD9C1236A1D604A98, 0xBF54B462A23EA7D2, 0x7BE91369683374F0 },
		{ Blend, "blend", Kind::Float, 16, 20, 1, 0xE90313A6B99B77ED, 0x3EC7D73BBBB0564D, 0xD3BFD5EB787569EF },
		{ UNet11, "U-Net 11", Kind::Float, 16, 16, 9, 0x09589ECF047FE032, 0xAE20FF9DFA328ED0, 0xD94EFF7F124D4BE8 },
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
	bool Convert(const Found& found, const Expected& layer, Numbers& numbers)
	{
		// The stack offsets the parameters are written to
		constexpr uint32_t Positive = 0x58, Shift = 0x60, NegativeShift = 0x68, LimitBits = 0x70, Inputs = 0x78, Outputs = 0x80;
		const bool isStem = layer.taps == 4;

		if (StackWord(found.code, Inputs) != int32_t(layer.inputs * (isStem ? 4 : 1)) || StackWord(found.code, Outputs) != int32_t(layer.outputs))
			return false;

		// Model 18's stem has a 20th input that is always 0. XeFG gives it weights by mistake, each output the ones that the next output
		// has for input 0. The bias below takes them out again but for float rounding, so they stay for the same bits
		constexpr uint32_t StemInputs = 20;
		const bool minus128 = isStem || layer.layer == UNet0;
		numbers.inputs = isStem ? StemInputs : layer.inputs;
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

std::optional<Network> Weights::Read(Bytes file, Model model, std::string& error)
{
	const auto sections = Sections(file);
	if (!sections)
	{
		error = "not a 64-bit dll, or a part of one";
		return std::nullopt;
	}

	const std::span<const Expected> layers = model == Model::MultiFrame ? std::span<const Expected>(MultiFrameLayers) : DefaultLayers;
	Network network;
	std::array<bool, LayerCount> done{};
	bool dithered = false;

	for (const auto& section : *sections)
	{
		const Bytes bytes = file.subspan(section.offset, section.size);

		if (section.code)
		{
			const auto tables = TablesIn(bytes);

			for (const auto& layer : layers)
				if (const uint32_t i = layer.layer; !done[i])
					if (const auto found = FindLayer(file, *sections, section, tables, layer))
						done[i] = Convert(*found, layer, network.layers[i]);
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

	for (const auto& layer : layers)
		if (!done[layer.layer])
		{
			error = std::format("the network's layer \"{}\" isn't in it", layer.name);
			return std::nullopt;
		}

	if (!dithered)
	{
		error = "the stem's dither isn't in it";
		return std::nullopt;
	}

	return network;
}
