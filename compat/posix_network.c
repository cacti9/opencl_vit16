#include <dirent.h>

// The course Network.c includes the Windows dirent.h with quotes. Skip that
// header using its guard, and compile the original loader against POSIX dirent.
#define DIRENT_H
#include "../Network.c"
