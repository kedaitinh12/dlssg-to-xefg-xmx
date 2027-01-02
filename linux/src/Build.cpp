#include "Build.h"

// The only file that gets them, so that another commit doesn't compile everything
#define TEXT_OF_(x) #x
#define TEXT_OF(x) TEXT_OF_(x)

std::string Build::Name()
{
	const std::string number = TEXT_OF(BUILD_NUMBER), commit = TEXT_OF(BUILD_COMMIT);
	return (number == "dev" ? "dev build" : "build " + number) + (commit == "dev" ? "" : " (" + commit + ")");
}
