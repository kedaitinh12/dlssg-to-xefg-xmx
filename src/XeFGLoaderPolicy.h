#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform pre-load validation policy for libxess_fg.dll (v17r58a):
//   - 64-bit PE header / machine check (prevents loading 32-bit or corrupt files)
//   - Minimum version check (>= 1.3.1.0, XeSS SDK 3.0.2+)
//   - Intel Authenticode trust classification (offline-safe, Wine/Proton chain-aware)
//   - Actionable user-facing diagnostic messages with concrete fix instructions

#include "PeVersion.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace XeFGLoaderPolicy
{

inline constexpr PeVersion::FileVersion kMinSupportedVersion{ 1u, 3u, 1u, 0u };
inline constexpr uint16_t kPeMachineAmd64 = 0x8664u;
inline constexpr uint16_t kPeMachineI386 = 0x014Cu;

// Well-known WinVerifyTrust HRESULT codes (as uint32_t for cross-platform policy testing).
inline constexpr uint32_t kTrustSuccess = 0x00000000u;
inline constexpr uint32_t kTrustNoSignature = 0x800B0100u;     // TRUST_E_NOSIGNATURE
inline constexpr uint32_t kTrustBadDigest = 0x80096010u;       // TRUST_E_BAD_DIGEST
inline constexpr uint32_t kTrustTimeStamp = 0x80096005u;       // TRUST_E_TIME_STAMP
inline constexpr uint32_t kTrustExplicitDistrust = 0x800B0111u;// TRUST_E_EXPLICIT_DISTRUST
inline constexpr uint32_t kTrustSubjectNotTrusted = 0x800B0004u;// TRUST_E_SUBJECT_NOT_TRUSTED
inline constexpr uint32_t kCertExpired = 0x800B0101u;          // CERT_E_EXPIRED
inline constexpr uint32_t kCertUntrustedRoot = 0x800B0109u;    // CERT_E_UNTRUSTEDROOT
inline constexpr uint32_t kCertChaining = 0x800B010Au;         // CERT_E_CHAINING

enum class SignatureStatus : uint8_t
{
	ValidIntel = 0,
	UntrustedIntelChain = 1, // Embedded Intel cert present, but OS root/chain failed (offline Windows / Wine)
	WrongSigner = 2,         // Signed by a non-Intel publisher (e.g. renamed DLL)
	Unsigned = 3,            // No valid Authenticode signature
	Tampered = 4,            // Hash mismatch (TRUST_E_BAD_DIGEST) or explicitly distrusted
	VerifierUnavailable = 5, // wintrust.dll not available
};

enum class PreflightOutcome : uint8_t
{
	Allow = 0,
	AllowWithWarning = 1,
	RejectBadPe = 2,
	RejectTooOld = 3,
	RejectSignature = 4,
};

struct PreflightDecision
{
	PreflightOutcome outcome{ PreflightOutcome::Allow };
	std::string reason;      // short machine-friendly reason tag
	std::string diagnostic;  // actionable user-facing message
};

inline int CompareVersion(const PeVersion::FileVersion& a, const PeVersion::FileVersion& b) noexcept
{
	if (a.major != b.major) return a.major < b.major ? -1 : 1;
	if (a.minor != b.minor) return a.minor < b.minor ? -1 : 1;
	if (a.build != b.build) return a.build < b.build ? -1 : 1;
	if (a.revision != b.revision) return a.revision < b.revision ? -1 : 1;
	return 0;
}

inline bool IsVersionAtLeast(const PeVersion::FileVersion& v, const PeVersion::FileVersion& minV) noexcept
{
	return CompareVersion(v, minV) >= 0;
}

inline uint16_t ReadLe16(const uint8_t* p) noexcept
{
	return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}

// Parses DOS + PE signature and IMAGE_FILE_HEADER.Machine from raw file header bytes.
inline bool ParsePeMachine(const uint8_t* data, size_t size, uint16_t& machineOut) noexcept
{
	machineOut = 0u;
	if (!data || size < 0x40u)
		return false;
	if (data[0] != 'M' || data[1] != 'Z')
		return false;
	const uint32_t peOff = PeVersion::ReadLe32(data + 0x3Cu);
	if (peOff < 0x40u || static_cast<size_t>(peOff) + 6u > size)
		return false;
	if (data[peOff] != 'P' || data[peOff + 1] != 'E' || data[peOff + 2] != 0 || data[peOff + 3] != 0)
		return false;
	machineOut = ReadLe16(data + peOff + 4u);
	return true;
}

// Case-insensitive check for official Intel code-signing publisher names
// (e.g. "Intel(R) Corporation", "Intel Corporation", "Intel(R) Graphics...").
inline bool IsIntelSignerName(std::string_view signer) noexcept
{
	if (signer.size() < 5u)
		return false;
	constexpr char kNeedle[] = "intel";
	for (size_t i = 0; i + 5u <= signer.size(); ++i)
	{
		bool match = true;
		for (size_t j = 0; j < 5u; ++j)
		{
			const unsigned char c = static_cast<unsigned char>(signer[i + j]);
			if (static_cast<char>(std::tolower(c)) != kNeedle[j])
			{
				match = false;
				break;
			}
		}
		if (match)
		{
			// Require word boundary before "intel" (start of string or non-alnum)
			const bool leftOk = (i == 0u) || !std::isalnum(static_cast<unsigned char>(signer[i - 1u]));
			const bool rightOk = (i + 5u == signer.size()) || !std::isalnum(static_cast<unsigned char>(signer[i + 5u]));
			if (leftOk && rightOk)
				return true;
		}
	}
	return false;
}

inline SignatureStatus ClassifyTrustResult(uint32_t trustStatus, std::string_view signerName) noexcept
{
	const bool intel = IsIntelSignerName(signerName);
	if (trustStatus == kTrustSuccess)
		return intel ? SignatureStatus::ValidIntel : SignatureStatus::WrongSigner;
	if (trustStatus == kTrustBadDigest || trustStatus == kTrustExplicitDistrust)
		return SignatureStatus::Tampered;
	if (trustStatus == kTrustNoSignature || trustStatus == kTrustSubjectNotTrusted)
		return SignatureStatus::Unsigned;
	if (trustStatus == kCertExpired || trustStatus == kCertUntrustedRoot ||
		trustStatus == kCertChaining || trustStatus == kTrustTimeStamp)
	{
		return intel ? SignatureStatus::UntrustedIntelChain : SignatureStatus::WrongSigner;
	}
	if (signerName.empty())
		return SignatureStatus::Unsigned;
	return intel ? SignatureStatus::UntrustedIntelChain : SignatureStatus::WrongSigner;
}

inline PreflightDecision EvaluatePreflight(
	bool peOk,
	uint16_t machine,
	bool hasVersion,
	const PeVersion::FileVersion& version,
	SignatureStatus sig,
	std::string_view signerName,
	bool allowUntrusted)
{
	PreflightDecision d{};

	if (!peOk)
	{
		d.outcome = PreflightOutcome::RejectBadPe;
		d.reason = "not_a_pe";
		d.diagnostic = "libxess_fg.dll is corrupted or not a valid Windows DLL. "
			"Copy the official x64 Intel libxess_fg.dll (>= 1.3.1 from XeSS SDK 3.0.2+) next to the mod or OptiScaler (keep only one copy).";
		return d;
	}
	if (machine != kPeMachineAmd64)
	{
		char hexBuf[16]{};
		std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(machine));
		d.outcome = PreflightOutcome::RejectBadPe;
		d.reason = "wrong_arch";
		d.diagnostic = std::string("libxess_fg.dll is not a 64-bit x64 DLL (machine=") + hexBuf +
			"). Replace it with the x64 Intel libxess_fg.dll (>= 1.3.1 from XeSS SDK 3.0.2+).";
		return d;
	}

	if (hasVersion && !IsVersionAtLeast(version, kMinSupportedVersion))
	{
		d.outcome = PreflightOutcome::RejectTooOld;
		d.reason = "too_old";
		d.diagnostic = "libxess_fg.dll " + PeVersion::Format(version) + " is too old (need >= " +
			PeVersion::Format(kMinSupportedVersion) +
			" from XeSS SDK 3.0.2+). Replace it and keep only one copy next to the mod or OptiScaler.";
		return d;
	}

	switch (sig)
	{
	case SignatureStatus::ValidIntel:
		d.outcome = PreflightOutcome::Allow;
		d.reason = "ok";
		return d;

	case SignatureStatus::UntrustedIntelChain:
		d.outcome = PreflightOutcome::AllowWithWarning;
		d.reason = "untrusted_intel_chain";
		d.diagnostic = "libxess_fg.dll has an Intel certificate (" + std::string(signerName) +
			") but OS chain verification did not complete (offline/Wine root store); allowing load.";
		return d;

	case SignatureStatus::VerifierUnavailable:
		d.outcome = PreflightOutcome::AllowWithWarning;
		d.reason = "verifier_unavailable";
		d.diagnostic = "Windows Authenticode verifier (wintrust.dll) unavailable; skipping signature check.";
		return d;

	case SignatureStatus::Tampered:
		if (allowUntrusted)
		{
			d.outcome = PreflightOutcome::AllowWithWarning;
			d.reason = "tampered_override";
			d.diagnostic = "libxess_fg.dll signature digest failed, allowed via XEFG_ALLOW_UNTRUSTED_XEFG_DLL=1.";
			return d;
		}
		d.outcome = PreflightOutcome::RejectSignature;
		d.reason = "tampered";
		d.diagnostic = "libxess_fg.dll failed Authenticode integrity check (corrupted or tampered file). "
			"Re-copy the official Intel libxess_fg.dll (>= 1.3.1 from XeSS SDK 3.0.2+).";
		return d;

	// Unsigned or another publisher only warns: Wine/Proton's WinVerifyTrust can report a genuine Intel DLL as
	// unsigned, and XeFG::BindOrMatch still accepts only known builds or version-checked scanned ones.
	case SignatureStatus::WrongSigner:
		d.outcome = PreflightOutcome::AllowWithWarning;
		d.reason = "wrong_signer";
		d.diagnostic = "libxess_fg.dll is signed by '" + std::string(signerName.empty() ? "unknown" : signerName) +
			"' instead of Intel; loading anyway. If frame generation misbehaves, use the official Intel libxess_fg.dll (>= 1.3.1) and keep only one copy.";
		return d;

	case SignatureStatus::Unsigned:
	default:
		d.outcome = PreflightOutcome::AllowWithWarning;
		d.reason = "unsigned";
		d.diagnostic = "libxess_fg.dll has no verifiable Intel Authenticode signature (normal on some Wine/Proton setups); loading anyway. "
			"If frame generation misbehaves, use the official Intel libxess_fg.dll (>= 1.3.1) and keep only one copy.";
		return d;
	}
}

// Single-module binding policy: at most one libxess_fg.dll HMODULE may own the process-wide XeFG API table.
// First module to bind wins; later attempts for a different HMODULE are rejected without touching the bound table.
enum class ModuleBindDecision : uint8_t
{
	InvalidCandidate, // candidateModule == 0
	BindNew,          // boundModule == 0 && candidateModule != 0
	AlreadyBoundSame, // boundModule == candidateModule
	RejectConflict,   // boundModule != 0 && boundModule != candidateModule
};

constexpr ModuleBindDecision DecideModuleBind(uintptr_t boundModule, uintptr_t candidateModule) noexcept
{
	if (candidateModule == 0u)
		return ModuleBindDecision::InvalidCandidate;
	if (boundModule == 0u)
		return ModuleBindDecision::BindNew;
	if (boundModule == candidateModule)
		return ModuleBindDecision::AlreadyBoundSame;
	return ModuleBindDecision::RejectConflict;
}

} // namespace XeFGLoaderPolicy
