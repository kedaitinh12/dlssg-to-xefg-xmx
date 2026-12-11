#include "RuntimePayload.h"
#include "Sha256.h"

#include <algorithm>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <cstdlib>
#endif
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace xess_payload
{
	namespace
	{
		std::string PathToUtf8(const std::filesystem::path& path) noexcept
		{
			try
			{
				const auto u8 = path.u8string();
				return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
			}
			catch (...)
			{
				return "<non-utf8-path>";
			}
		}

		// MFG-Unlocker's pinned XeSS program manifest (BUILD.md). Another set is refused, its program keys mean
		// something else
		constexpr char ManifestSha256[] = "d74bd783d29280ed372653701ce9b0395362e381faace1213206e0bdd9bfc9e5";
		constexpr size_t ProgramCount = 54;
		constexpr size_t MaxProgramBytes = 1000000;

		std::vector<unsigned char> ReadFile(const std::filesystem::path& path)
		{
			std::ifstream file(path, std::ios::binary);

			if (!file)
				throw std::runtime_error("can't open " + PathToUtf8(path));

			std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});

			if (file.bad() || bytes.size() > MaxProgramBytes)
				throw std::runtime_error("can't read " + PathToUtf8(path));

			return bytes;
		}
	} // namespace

	std::string Hash(std::span<const unsigned char> bytes)
	{
		sha256_util::Digest digest{};

		if (!sha256_util::Compute(bytes.data(), bytes.size(), digest))
			throw std::runtime_error("hash failed");

		return sha256_util::LowerHex(digest);
	}

	Programs LoadPrograms(const std::filesystem::path& root)
	{
		const auto manifest = ReadFile(root / "programs.tsv");

		if (Hash(manifest) != ManifestSha256)
			throw std::runtime_error("programs.tsv is not the pinned XeSS program set");

		Programs programs;
		std::istringstream input(std::string(manifest.begin(), manifest.end()));
		std::string line;

		while (std::getline(input, line))
		{
			if (!line.empty() && line.back() == '\r')
				line.pop_back();

			if (line.empty())
				continue;

			std::istringstream row(line);
			std::string key, hash, extra;

			if (!(row >> key >> hash) || (row >> extra) || key.size() < 4 || key.size() > 24 || hash.size() != 64 ||
				!std::ranges::all_of(key, [](char c) { return c >= '0' && c <= '9'; }))
			{
				throw std::runtime_error("malformed programs.tsv row: " + line);
			}

			const auto path = root / (key + ".dxil");
			auto bytes = ReadFile(path);

			// A DXBC container states its own size at 24
			uint32_t size = 0;
			if (bytes.size() >= 28)
				memcpy(&size, bytes.data() + 24, sizeof(size));

			if (bytes.size() < 32 || memcmp(bytes.data(), "DXBC", 4) != 0 || size != bytes.size())
				throw std::runtime_error("not a DXIL program: " + PathToUtf8(path));

			if (Hash(bytes) != hash)
				throw std::runtime_error("hash mismatch: " + PathToUtf8(path));

			if (!programs.emplace(key, std::move(bytes)).second)
				throw std::runtime_error("duplicate program " + key);
		}

		if (programs.size() != ProgramCount)
			throw std::runtime_error("expected " + std::to_string(ProgramCount) + " programs, found " +
									 std::to_string(programs.size()));

		return programs;
	}

	std::vector<Replacement> LoadReplacements(const std::filesystem::path& root)
	{
		// Allow A/B benchmarking or opt-out via environment variable.
#ifdef _WIN32
		{
			char envBuf[8]{};
			const DWORD envLen = GetEnvironmentVariableA("XEFG_DISABLE_SPLAT_REPLACEMENT", envBuf, sizeof(envBuf));
			if (envLen == 1 && envBuf[0] == '1')
				return {};
		}
#else
		if (const char* disable = std::getenv("XEFG_DISABLE_SPLAT_REPLACEMENT");
			disable && disable[0] == '1' && disable[1] == '\0')
		{
			return {};
		}
#endif

		struct Spec
		{
			const char* name;
			const char* relFile;
			const char* paddedName;
			const char* paddedRelFile;
			const char* nativeHash;
			size_t nativeBytes;
		};

		// Byte-identical motion-aware splat replacements (splat.1 / splat.2 from MFG-Unlocker, MIT),
		// plus optional v17r61 padded companion variants for smallInputs / HalfInputs.
		// Matched strictly by exact native Intel DXIL size + SHA-256 before swapping.
		static constexpr Spec kSpecs[] = {
			{
				"splat_motion_aware",
				"splat_motion_aware.dxil",
				"splat_motion_aware_padded",
				"splat_motion_aware_padded.dxil",
				"3f3f91d2ecd4345042f0519f7455776314be9e7730453a3fcb42c57f0acb49b5",
				4008,
			},
			{
				"splat_motion_aware_inverted",
				"splat_motion_aware_inverted.dxil",
				"splat_motion_aware_inverted_padded",
				"splat_motion_aware_inverted_padded.dxil",
				"c3649191906bdd300462dbafe6add8f82b09e8e10c41e92784a209d99513224b",
				4012,
			},
		};

		const auto dir = root / "replacements";
		std::error_code ec;
		if (!std::filesystem::is_directory(dir, ec))
			return {};

		std::vector<Replacement> out;
		for (const auto& spec : kSpecs)
		{
			const auto path = dir / spec.relFile;
			if (!std::filesystem::is_regular_file(path, ec))
				continue;

			try
			{
				auto bytes = ReadFile(path);
				uint32_t containerSize = 0;
				if (bytes.size() >= 28)
					memcpy(&containerSize, bytes.data() + 24, sizeof(containerSize));
				if (bytes.size() < 32 || memcmp(bytes.data(), "DXBC", 4) != 0 || containerSize != bytes.size())
					continue;

				Replacement r;
				r.name = spec.name;
				r.nativeHash = spec.nativeHash;
				r.nativeBytes = spec.nativeBytes;
				r.bytes = std::move(bytes);
				const auto paddedPath = dir / spec.paddedRelFile;
				if (std::filesystem::is_regular_file(paddedPath, ec))
				{
					auto pbytes = ReadFile(paddedPath);
					uint32_t pSize = 0;
					if (pbytes.size() >= 28)
						memcpy(&pSize, pbytes.data() + 24, sizeof(pSize));
					if (pbytes.size() >= 32 && memcmp(pbytes.data(), "DXBC", 4) == 0 && pSize == pbytes.size())
					{
						r.paddedName = spec.paddedName;
						r.paddedBytes = std::move(pbytes);
					}
				}
				out.push_back(std::move(r));
			}
			catch (...)
			{
				// Strictly optional: skip unreadable replacements without affecting startup.
			}
		}
		return out;
	}

	std::vector<unsigned char> LoadPaddedSplatDxil(const std::filesystem::path& root, bool inverted)
	{
		const auto path = root / "replacements" /
			(inverted ? "splat_motion_aware_inverted_padded.dxil" : "splat_motion_aware_padded.dxil");
		std::error_code ec;
		if (!std::filesystem::is_regular_file(path, ec))
			return {};
		try
		{
			auto bytes = ReadFile(path);
			uint32_t containerSize = 0;
			if (bytes.size() >= 28)
				memcpy(&containerSize, bytes.data() + 24, sizeof(containerSize));
			if (bytes.size() < 32 || memcmp(bytes.data(), "DXBC", 4) != 0 || containerSize != bytes.size())
				return {};
			return bytes;
		}
		catch (...)
		{
			return {};
		}
	}
} // namespace xess_payload
