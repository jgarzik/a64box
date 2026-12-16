// SPDX-License-Identifier: GPL-3.0-only
// Accesses memory in every way, for the watchpoints of tools/check-gdb.
.arch armv8.2-a+crypto
.text
    b start
    .long 0
    .quad 0x80000, end - .text, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0
start:
    mov x0, #(3 << 20)
    msr cpacr_el1, x0

    // Map RAM as normal memory, which unaligned and exclusive accesses need.
    adr x4, table
    msr ttbr0_el1, x4
    mov x4, #0xff
    msr mair_el1, x4
    ldr x4, =0x00803520
    msr tcr_el1, x4
    isb
    mrs x4, sctlr_el1
    orr x4, x4, #1
    msr sctlr_el1, x4
    isb

    adr x1, buffer
    add x2, x1, #16
    mov x10, #0
loop:
    add x10, x10, #1
    // Near misses.
    str x10, [x1, #8]
    str x10, [x1, #24]
    ldr x11, [x1, #8]
    ldr x11, [x1, #24]
    // Plain accesses of each size.
    str x10, [x2]
    str w10, [x2, #4]
    strh w10, [x2, #2]
    strb w10, [x2, #7]
    str q0, [x2]
    ldr x11, [x2]
    ldr w11, [x2, #4]
    ldrsh x11, [x2, #2]
    ldrb w11, [x2, #7]
    ldr q1, [x2]
    // Unaligned ones that overlap the start or the end.
    str x10, [x1, #12]
    str x10, [x1, #20]
    ldr x11, [x1, #12]
    ldr x11, [x1, #20]
    // Pairs with the watched half first or second, and writeback.
    stp x10, x11, [x2]
    stp x10, x11, [x1, #8]
    stp q0, q1, [x1]
    ldp x12, x13, [x2]
    ldp x12, x13, [x1, #8]
    ldp q2, q3, [x1]
    str x10, [x2], #8
    ldr x11, [x2, #-8]!
    // Several registers.
    st1 {v0.16b, v1.16b}, [x1]
    ld1 {v2.16b, v3.16b}, [x1]
    st2 {v0.4s, v1.4s}, [x1]
    ld2 {v2.4s, v3.4s}, [x1]
    st1 {v0.b}[3], [x2]
    ld1r {v2.2d}, [x2]
    // Ordered and exclusive accesses.
    stlr x10, [x2]
    ldar x11, [x2]
    ldr x11, [x1, #32]
    ldxr x11, [x2]
store_exclusive:
    stxr w12, x11, [x2]
    ldxp x11, x12, [x2]
    clrex
    // Atomics.
    ldadd x10, x11, [x2]
    swp x10, x11, [x2]
    mov x11, #-1
    cas x11, x10, [x2]
    ldr x12, [x2]
    cas x12, x10, [x2]
    mov x12, x10
    mov x13, x10
    casp x12, x13, x10, x11, [x2]
    // A whole block.
    dc zva, x2
    // Across a page, with the watched bytes in the next one.
    str x10, [x1, #-4]
    ldr x11, [x1, #-4]
    b loop

.balign 4096
table:
    .quad 0
    .quad 0x40000000 | 0x701
.balign 4096
    .space 4096
buffer:
    .space 4096
end:
