// SPDX-License-Identifier: GPL-3.0-only
// Minimal arm64 Linux header for both direct-boot paths.
.text
    b start
    .long 0
    .quad 0x80000, end - .text, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0
start:
    cbz x0, fail
    cbnz x1, fail
    cbnz x2, fail
    cbnz x3, fail
    ldr w4, [x0]
    rev w4, w4
    ldr w5, =0xd00dfeed
    cmp w4, w5
    b.ne fail
    mrs x4, CurrentEL
    cmp x4, #4
    b.ne fail

    // Send SGI 5 to self and check acknowledge and deactivation.
    mov x8, #0x08000000
    mov x9, #0x08010000
    mov w4, #1
    str w4, [x8]
    str w4, [x9]
    mov w4, #0xff
    str w4, [x9, #4]
    mov w4, #(1 << 5)
    str w4, [x8, #0x100]
    ldr w4, =0x02000005
    str w4, [x8, #0xf00]
    dsb sy
    ldr w4, [x9, #12]
    cmp w4, #5
    b.ne fail
    str w4, [x9, #16]
    dsb sy
    ldr w4, [x9, #12]
    cmp w4, #1023
    b.ne fail

    // Map only the RAM block through TTBR0. A load at 0x1000 must
    // fault at level 1 and leave the preceding arithmetic visible.
    adr x4, vectors
    msr vbar_el1, x4
    adr x4, table
    msr ttbr0_el1, x4
    mov x4, #0xff
    msr mair_el1, x4
    ldr x4, =0x00803520
    msr tcr_el1, x4
    isb
    mrs x10, sctlr_el1
    orr x4, x10, #1
    msr sctlr_el1, x4
    isb
    mov x5, #41
    mov x6, #7
    mov x7, #0
    mov x8, #0x1000
    add x5, x5, #1
fault:
    ldr x6, [x8]
    add x7, x7, #1
    msr sctlr_el1, x10
    isb
    cmp x7, #2
    b.ne fail
    mov w4, #'P'
    b finish
fail:
    mov w4, #'F'
finish:
    mov x8, #0x09000000
    str w4, [x8]
    ldr w0, =0x84000008
    hvc #0
    b .
    .ltorg

.balign 2048
vectors:
    .space 0x200
    mrs x11, elr_el1
    adr x12, fault
    cmp x11, x12
    b.ne abort
    mrs x12, far_el1
    cmp x12, x8
    b.ne abort
    mrs x12, esr_el1
    and x13, x12, #63
    cmp x13, #5
    b.ne abort
    lsr x12, x12, #26
    cmp x12, #0x25
    b.ne abort
    cmp x5, #42
    b.ne abort
    cmp x6, #7
    b.ne abort
    cbnz x7, abort
    mov x7, #1
    add x11, x11, #4
    msr elr_el1, x11
    eret
abort:
    msr sctlr_el1, x10
    isb
    b fail

.balign 4096
table:
    .quad 0, 0x40000701, 0, 0
end:
