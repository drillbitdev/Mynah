/*
 * Mynah.app launcher (macOS, dev mode).
 *
 * macOS only grants microphone and "System Audio Recording" access to an
 * app whose Info.plist explains why it needs them; a Python interpreter
 * started from a terminal has no such bundle, so Discord's audio would
 * record as silence. This tiny executable is the app's main binary: it
 * starts the project's Python (paths baked in by build_app.sh) as a child
 * process, so macOS attributes the permissions to Mynah.app.
 */
#include <spawn.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MYNAH_PYTHON
#error "build with -DMYNAH_PYTHON=... (see build_app.sh)"
#endif

extern char **environ;

int main(void) {
    char *argv[] = {MYNAH_PYTHON, MYNAH_RUN_PY, 0};
    pid_t pid;
    int status = 1;

    if (chdir(MYNAH_PROJECT_ROOT) != 0) return 1;
    setenv("MYNAH_MAC_APP", "1", 1);
    if (posix_spawn(&pid, argv[0], 0, 0, argv, environ) != 0) return 1;
    if (waitpid(pid, &status, 0) < 0) return 1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
