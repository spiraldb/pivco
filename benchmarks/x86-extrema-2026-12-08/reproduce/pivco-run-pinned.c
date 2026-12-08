// SPDX-License-Identifier: Apache-2.0
// Functional source reproducer for the measured fixed-argv0, CPU-4 launcher.
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fputs("usage: pivco-run-pinned PROGRAM [ARG ...]\n", stderr);
        return 64;
    }
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(4, &cpus);
    if (sched_setaffinity(0, sizeof(cpus), &cpus)) {
        perror("sched_setaffinity");
        return 1;
    }
    char *program = argv[1];
    argv[1] = "pivco-x86-bench";
    execv(program, argv + 1);
    perror("execv");
    return 127;
}
