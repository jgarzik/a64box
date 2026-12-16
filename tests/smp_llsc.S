// SPDX-License-Identifier: GPL-3.0-only
// Multi-vCPU private-granule LDXR/STXR scaling benchmark.
// Each vCPU loops ITERS times performing two LDXR/STXR increments on its own
// private 4 KiB page: [page + 0] and [page + STRIDE].
// STRIDE=0 stays on one 16-byte ERG; STRIDE=64 alternates between two distinct
// ERGs (and cache lines) on every pair.
.text
    b start
    .long 0
    .quad 0x80000, end - .text, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0

start:
    // Control block at 0x40ff0000 (cache-line separated fields):
    //   +0x00: start_flag
    //   +0x40: ready_count
    //   +0x80: done_count
    //   +0xc0: fail_flag
    ldr x9, =0x40ff0000
    str xzr, [x9, #0x00]
    str xzr, [x9, #0x40]
    str xzr, [x9, #0x80]
    str xzr, [x9, #0xc0]

    // Zero private counter slots for vCPUs 0..NCPU-1.
    mov x10, #0x41000000
    mov x1, #0
zero_loop:
    add x2, x10, x1, lsl #12
    str xzr, [x2]
.if STRIDE
    str xzr, [x2, #STRIDE]
.endif
    add x1, x1, #1
    cmp x1, #NCPU
    b.lo zero_loop
    dmb sy

    // Bring up secondary vCPUs 1..NCPU-1 via PSCI_CPU_ON.
    mov x19, #1
boot_loop:
    cmp x19, #NCPU
    b.hs boot_done
    ldr x0, =0xc4000003
    mov x1, x19
    adr x2, worker
    mov x3, x19
    hvc #0
    cbnz x0, boot_fail
    add x19, x19, #1
    b boot_loop

boot_fail:
    mov w4, #'F'
    b finish

boot_done:
    // Wait for all secondary vCPUs to reach the start barrier.
    add x11, x9, #0x40
wait_ready:
    ldar x2, [x11]
    cmp x2, #(NCPU - 1)
    b.ne wait_ready

    // Release all vCPUs simultaneously.
    mov x1, #1
    stlr x1, [x9]

    // vCPU 0 enters the worker body with x0 = 0.
    mov x0, #0

worker:
    ldr x9, =0x40ff0000
    cbz x0, worker_go

    // Secondary vCPU signals ready and waits for start_flag.
    add x11, x9, #0x40
ready_inc:
    ldaxr x2, [x11]
    add x2, x2, #1
    stlxr w3, x2, [x11]
    cbnz w3, ready_inc
wait_start:
    ldar x2, [x9]
    cbz x2, wait_start

worker_go:
    mov x10, #0x41000000
    add x10, x10, x0, lsl #12
    add x11, x10, #STRIDE
    ldr x5, =ITERS

bench_loop:
1:  ldxr x2, [x10]
    add x2, x2, #1
    stxr w3, x2, [x10]
    cbnz w3, 1b
2:  ldxr x2, [x11]
    add x2, x2, #1
    stxr w3, x2, [x11]
    cbnz w3, 2b
    subs x5, x5, #1
    b.ne bench_loop

    // Verify per-vCPU private counts.
    ldr x6, =ITERS
    ldr x2, [x10]
.if STRIDE
    cmp x2, x6
    b.ne mark_fail
    ldr x2, [x11]
    cmp x2, x6
    b.ne mark_fail
.else
    lsl x6, x6, #1
    cmp x2, x6
    b.ne mark_fail
.endif
    b verify_done

mark_fail:
    add x12, x9, #0xc0
    mov x1, #1
    stlr x1, [x12]

verify_done:
    cbz x0, vcpu0_wait

    // Secondary vCPU increments done_count and turns itself off.
    add x12, x9, #0x80
done_inc:
    ldaxr x2, [x12]
    add x2, x2, #1
    stlxr w3, x2, [x12]
    cbnz w3, done_inc
    ldr w0, =0x84000002
    hvc #0
    b .

vcpu0_wait:
    add x12, x9, #0x80
wait_done:
    ldar x2, [x12]
    cmp x2, #(NCPU - 1)
    b.ne wait_done

    add x12, x9, #0xc0
    ldar x2, [x12]
    cbnz x2, vcpu0_fail
    mov w4, #'P'
    b finish
vcpu0_fail:
    mov w4, #'F'

finish:
    mov x8, #0x09000000
    str w4, [x8]
    ldr w0, =0x84000008
    hvc #0
    b .
    .ltorg
end:
