// Which build this is: the release's number and commit, set by .github/workflows/release.yml, or for a build of dev/linux/build.sh
// the commit it stands on, with a plus and the time where there are changes on top
#pragma once

#include <string>

namespace Build
{
	// "build 31 (deab695)", "dev build (deab695+1227.1940)", "dev build" for one that nothing was said about
	std::string Name();
} // namespace Build
