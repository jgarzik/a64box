// SPDX-License-Identifier: GPL-3.0-only
// Bind the single-vCPU C engine without exposing its internal layout to Rust.
#define _GNU_SOURCE
#include "devices.h"
#include "jit/jit.h"
#include "tty.h"
#include <poll.h>
#include <stdlib.h>
#include <time.h>

static void idle(Machine *machine) {
    CPU *cpu = &machine->cpu;
    if (!cpu->irq_line && !cpu->fiq_line) {
        uint64_t ns = timer_next_deadline_ns(machine);
        if (ns > 50000000)
            ns = 50000000;
        struct timespec timeout = { .tv_nsec = (long)ns };
        struct pollfd input = { .fd = 0, .events = POLLIN };
        static bool closed;
        ppoll(&input, closed ? 0 : 1, &timeout, NULL);
        if (input.revents & (POLLHUP | POLLERR | POLLNVAL))
            closed = true;
        timer_check(machine);
        pl011_rx_poll(machine);
    }
    if (cpu->irq_line || cpu->fiq_line)
        cpu->halted = false;
}

// Exactly one invocation per process. Engine caches belong to this machine.
int armemu_run(uint8_t *ram, size_t len, uint64_t entry, uint64_t dtb) {
    Machine machine = { .ram = ram, .ram_base = RAM_BASE, .ram_size = len };
    CPU *cpu = &machine.cpu;
    cpu->m = &machine;
    cpu_reset(cpu, entry, 1);
    cpu->x[0] = dtb;
    gic_create(&machine);
    gtimer_create(&machine);
    pl011_create(&machine, machine.gic);
    tty_raw_enable();
    g_jit = 1;
    while (g_jit && !cpu->stop) {
        timer_check(&machine);
        if (cpu->icount >= machine.io_poll_due) {
            pl011_rx_poll(&machine);
            machine.io_poll_due = cpu->icount + 65536;
        }
        if (jit_step(cpu, 4096, 0) == STEP_HALT)
            break;
        if (cpu->halted)
            idle(&machine);
    }
    tty_raw_disable();
    jit_stats_flush();
    free(machine.uart);
    free(machine.timer);
    free(machine.gic);
    jit_shutdown();
    return !g_jit ? 1 : cpu->reset ? 2 : 0;
}
