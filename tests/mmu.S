// SPDX-License-Identifier: GPL-3.0-only
// Checked pointer chase over 4096 pages. STRIDE must be odd. Each batch
// completes a whole number of circuits, with optional translation churn.
.text
    b start
    .long 0
    .quad 0x80000, end - .text, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0
start:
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
    mov x0, #0x41000000
    mov x1, #0
1:  add x2, x1, #STRIDE
    and x2, x2, #4095
    add x2, x0, x2, lsl #12
    add x3, x0, x1, lsl #12
    str x2, [x3]
    add x1, x1, #1
    cmp x1, #4096
    b.ne 1b
    mov x5, #BATCHES
    mov x3, x0
    mov x6, #0
2:
.if CHURN
    tlbi vmalle1
    dsb ish
    isb
.endif
    mov x4, #STEPS
3:  ldr x3, [x3]
    add x6, x6, x3
    subs x4, x4, #1
    b.ne 3b
    cmp x3, x0
    b.ne fail
    subs x5, x5, #1
    b.ne 2b
    ldr x7, =((0x41000000 + 2048 * 4095) * BATCHES * STEPS)
    cmp x6, x7
    b.ne fail
    mov w4, #'P'
    b finish
fail:
    mov w4, #'F'
finish:
    msr sctlr_el1, x10
    isb
    mov x8, #0x09000000
    str w4, [x8]
    ldr w0, =0x84000008
    hvc #0
    b .
    .ltorg
.balign 4096
table:
    .quad 0, 0x40000701, 0, 0
end:
