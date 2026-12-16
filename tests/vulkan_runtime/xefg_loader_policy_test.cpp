// SPDX-License-Identifier: GPL-3.0-or-later
//
// Linux unit tests for src/XeFGLoaderPolicy.h (v17r58a):
//   - PE header & x64 machine parsing (valid x64, 32-bit x86, truncated, bad magic)
//   - Minimum version comparisons (>= 1.3.1.0)
//   - Intel signer name matching (word boundaries, case-insensitivity, lookalike rejection)
//   - WinVerifyTrust status classification (ValidIntel, UntrustedIntelChain, WrongSigner, Unsigned, Tampered)
//   - EvaluatePreflight outcomes and XEFG_ALLOW_UNTRUSTED_XEFG_DLL override

#include "XeFGLoaderPolicy.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
int gChecks = 0;
int gFailed = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailed; \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)

std::vector<uint8_t> MakeMinimalPe(uint16_t machine, uint32_t peOffset = 0x80u)
{
	std::vector<uint8_t> buf(peOffset + 16u, 0u);
	buf[0] = 'M';
	buf[1] = 'Z';
	buf[0x3C] = static_cast<uint8_t>(peOffset & 0xFFu);
	buf[0x3D] = static_cast<uint8_t>((peOffset >> 8) & 0xFFu);
	buf[0x3E] = static_cast<uint8_t>((peOffset >> 16) & 0xFFu);
	buf[0x3F] = static_cast<uint8_t>((peOffset >> 24) & 0xFFu);
	buf[peOffset + 0] = 'P';
	buf[peOffset + 1] = 'E';
	buf[peOffset + 2] = 0;
	buf[peOffset + 3] = 0;
	buf[peOffset + 4] = static_cast<uint8_t>(machine & 0xFFu);
	buf[peOffset + 5] = static_cast<uint8_t>((machine >> 8) & 0xFFu);
	return buf;
}
} // namespace

int main()
{
	using namespace XeFGLoaderPolicy;

	// 1. PE header & machine parsing
	{
		uint16_t m = 0;
		auto pe64 = MakeMinimalPe(kPeMachineAmd64);
		CHECK(ParsePeMachine(pe64.data(), pe64.size(), m) && m == kPeMachineAmd64);

		auto pe32 = MakeMinimalPe(kPeMachineI386);
		CHECK(ParsePeMachine(pe32.data(), pe32.size(), m) && m == kPeMachineI386);

		pe64[0] = 'X';
		CHECK(!ParsePeMachine(pe64.data(), pe64.size(), m));

		auto badSig = MakeMinimalPe(kPeMachineAmd64);
		badSig[0x80] = 'N';
		CHECK(!ParsePeMachine(badSig.data(), badSig.size(), m));

		auto trunc = MakeMinimalPe(kPeMachineAmd64, 0x80u);
		trunc.resize(0x84u);
		CHECK(!ParsePeMachine(trunc.data(), trunc.size(), m));
		CHECK(!ParsePeMachine(nullptr, 128u, m));
	}

	// 2. Minimum version (>= 1.3.1.0)
	{
		CHECK(IsVersionAtLeast({ 1, 3, 1, 0 }, kMinSupportedVersion));
		CHECK(IsVersionAtLeast({ 1, 3, 1, 95 }, kMinSupportedVersion));
		CHECK(IsVersionAtLeast({ 1, 3, 4, 95 }, kMinSupportedVersion));
		CHECK(IsVersionAtLeast({ 1, 4, 0, 0 }, kMinSupportedVersion));
		CHECK(IsVersionAtLeast({ 2, 0, 0, 0 }, kMinSupportedVersion));
		CHECK(!IsVersionAtLeast({ 1, 3, 0, 99 }, kMinSupportedVersion));
		CHECK(!IsVersionAtLeast({ 1, 2, 9, 0 }, kMinSupportedVersion));
		CHECK(!IsVersionAtLeast({ 1, 0, 0, 0 }, kMinSupportedVersion));
		CHECK(!IsVersionAtLeast({ 0, 9, 9, 9 }, kMinSupportedVersion));
	}

	// 3. Intel signer name matching (word boundary & case-insensitive)
	{
		CHECK(IsIntelSignerName("Intel Corporation"));
		CHECK(IsIntelSignerName("Intel(R) Corporation"));
		CHECK(IsIntelSignerName("INTEL(R) Graphics Technology"));
		CHECK(IsIntelSignerName("intel"));
		CHECK(!IsIntelSignerName(""));
		CHECK(!IsIntelSignerName("NVIDIA Corporation"));
		CHECK(!IsIntelSignerName("Advanced Micro Devices, Inc."));
		CHECK(!IsIntelSignerName("NotIntel Corp"));
		CHECK(!IsIntelSignerName("Intelligence Software LLC"));
	}

	// 4. WinVerifyTrust classification
	{
		CHECK(ClassifyTrustResult(kTrustSuccess, "Intel(R) Corporation") == SignatureStatus::ValidIntel);
		CHECK(ClassifyTrustResult(kTrustSuccess, "NVIDIA Corporation") == SignatureStatus::WrongSigner);
		CHECK(ClassifyTrustResult(kTrustSuccess, "") == SignatureStatus::WrongSigner);
		CHECK(ClassifyTrustResult(kTrustBadDigest, "Intel Corporation") == SignatureStatus::Tampered);
		CHECK(ClassifyTrustResult(kTrustExplicitDistrust, "Intel Corporation") == SignatureStatus::Tampered);
		CHECK(ClassifyTrustResult(kTrustNoSignature, "") == SignatureStatus::Unsigned);
		CHECK(ClassifyTrustResult(kCertUntrustedRoot, "Intel(R) Corporation") == SignatureStatus::UntrustedIntelChain);
		CHECK(ClassifyTrustResult(kCertExpired, "Intel Corporation") == SignatureStatus::UntrustedIntelChain);
		CHECK(ClassifyTrustResult(kCertUntrustedRoot, "Other Corp") == SignatureStatus::WrongSigner);
	}

	// 5. EvaluatePreflight matrix
	{
		const PeVersion::FileVersion vOk{ 1, 3, 4, 95 };
		const PeVersion::FileVersion vOld{ 1, 2, 0, 10 };

		// Valid Intel x64 >= 1.3.1 -> Allow
		auto d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::ValidIntel, "Intel(R) Corporation", false);
		CHECK(d.outcome == PreflightOutcome::Allow);

		// Corrupt / non-PE -> RejectBadPe
		d = EvaluatePreflight(false, 0u, false, {}, SignatureStatus::Unsigned, "", true);
		CHECK(d.outcome == PreflightOutcome::RejectBadPe && d.reason == "not_a_pe" && !d.diagnostic.empty());

		// 32-bit x86 DLL -> RejectBadPe
		d = EvaluatePreflight(true, kPeMachineI386, true, vOk, SignatureStatus::ValidIntel, "Intel Corporation", true);
		CHECK(d.outcome == PreflightOutcome::RejectBadPe && d.reason == "wrong_arch" && d.diagnostic.find("0x014C") != std::string::npos);

		// Too old (1.2.0.10 < 1.3.1.0) -> RejectTooOld even if Intel-signed
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOld, SignatureStatus::ValidIntel, "Intel Corporation", true);
		CHECK(d.outcome == PreflightOutcome::RejectTooOld && d.reason == "too_old" && d.diagnostic.find("1.2.0.10") != std::string::npos);

		// Untrusted Intel chain (offline/Wine) -> AllowWithWarning
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::UntrustedIntelChain, "Intel Corporation", false);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "untrusted_intel_chain");

		// Verifier unavailable -> AllowWithWarning
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::VerifierUnavailable, "", false);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "verifier_unavailable");

		// Wrong signer -> AllowWithWarning (warn only), with or without the override
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::WrongSigner, "Other Corp", false);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "wrong_signer" && d.diagnostic.find("Other Corp") != std::string::npos);
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::WrongSigner, "Other Corp", true);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "wrong_signer");

		// Unsigned -> AllowWithWarning (Wine/Proton can report a genuine Intel DLL as unsigned)
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::Unsigned, "", false);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "unsigned");
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::Unsigned, "", true);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "unsigned");

		// Tampered -> RejectSignature by default, AllowWithWarning when allowUntrusted=true
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::Tampered, "Intel Corporation", false);
		CHECK(d.outcome == PreflightOutcome::RejectSignature && d.reason == "tampered");
		d = EvaluatePreflight(true, kPeMachineAmd64, true, vOk, SignatureStatus::Tampered, "Intel Corporation", true);
		CHECK(d.outcome == PreflightOutcome::AllowWithWarning && d.reason == "tampered_override");
	}

	// Single-module binding policy (v17r97): first-bound module wins, conflict rejected without touching bound API
	{
		constexpr uintptr_t kModA = 0x10000000u;
		constexpr uintptr_t kModB = 0x20000000u;
		CHECK(DecideModuleBind(0u, 0u) == ModuleBindDecision::InvalidCandidate);
		CHECK(DecideModuleBind(kModA, 0u) == ModuleBindDecision::InvalidCandidate);
		CHECK(DecideModuleBind(0u, kModA) == ModuleBindDecision::BindNew);
		CHECK(DecideModuleBind(kModA, kModA) == ModuleBindDecision::AlreadyBoundSame);
		CHECK(DecideModuleBind(kModA, kModB) == ModuleBindDecision::RejectConflict);
		CHECK(DecideModuleBind(kModB, kModA) == ModuleBindDecision::RejectConflict);
	}

	std::printf("xefg_loader_policy_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed == 0 ? 0 : 1;
}
