#include "Settings.h"

#include <cstdlib>
#include <string_view>

extern char** environ;

namespace
{
	constexpr std::string_view Prefix = "DLSSG_TO_XEFG_";
}

std::optional<std::string> Settings::Variable(const char* name)
{
	const char* value = std::getenv((std::string(Prefix) + name).c_str());
	if (!value || !*value)
		return std::nullopt;
	return value;
}

std::optional<bool> Settings::Switch(const char* name)
{
	const auto value = Variable(name);
	return value ? std::optional(value->front() != '0') : std::nullopt;
}

std::optional<int32_t> Settings::Number(const char* name)
{
	const auto value = Variable(name);
	return value ? std::optional<int32_t>(atoi(value->c_str())) : std::nullopt;
}

std::string Settings::Variables()
{
	std::string text;
	for (char** entry = environ; entry && *entry; entry++)
		if (const std::string_view variable = *entry; variable.starts_with(Prefix))
			text += (text.empty() ? "" : " ") + std::string(variable.substr(Prefix.size()));
	return text;
}
