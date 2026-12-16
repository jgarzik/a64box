// SPDX-License-Identifier: GPL-3.0-only
// A guest for tools/check-gdb to debug.
.text
    b start
    .long 0
    .quad 0x80000, end - .text, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0

    // The boot protocol leaves these open.
start:
    mov x4, #4
    cmp x4, #4
defined:
    mov x5, #5
    mov x6, #6
    add x7, x5, x6
    cmp x7, #11
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    isb
    fmov d3, #1.5

    // Map RAM twice: at its physical address and 1 GiB higher.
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

    // Only the last call goes through the upper mapping.
    mov x19, #0
1:  bl shared
    cmp x19, #0x3000
    b.ne 1b
    adr x9, shared
    mov x10, #(1 << 30)
    add x9, x9, x10
    blr x9

    // Start the second vCPU.
    ldr x0, =0xc4000003
    mov x1, #1
    adr x2, secondary
    mov x3, #77
    hvc #0

    // Work until the debugger chooses how to end.
    mov x20, #0
2:  bl tick
    ldr w0, ending
    cbz w0, 2b
call:
    hvc #0
    b .

shared:
    add x19, x19, #1
    ret

tick:
    add x20, x20, #1
    eor x21, x20, x20, lsl #3
    ret

secondary:
    mov x22, x0
    add x22, x22, #1
    add x22, x22, #1
3:  wfi
    b 3b

    // A PSCI function to call, or zero.
ending:
    .long 0
scratch:
    .quad 0x1122334455667788

.balign 4096
table:
    .quad 0
    .quad 0x40000000 | 0x701
    .quad 0x40000000 | 0x701
    .balign 4096
end:
