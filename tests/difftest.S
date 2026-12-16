// SPDX-License-Identifier: GPL-3.0-only
// Differential test runner. tools/difftest appends input sets and case
// descriptors after this image and fills the config block. Each case loads
// a full register state, executes one patched instruction and reports a
// hash, or the raw state, of everything the instruction could change.

.equ TEST_SP, 0x44000000
.equ FRAME_IN, TEST_SP - 0x1000
.equ WINDOW, 0x45000000 - 256
.equ STACK, 0x43000000
.equ UART, 0x09000000
.equ SET_SIZE, 0x300
.equ OUT_SIZE, 0x340

.text
    b start
    .long 0
    .quad 0x80000, 0, 2             // image size patched by the tool
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0
cfg:
    .quad 0, 0, 0, 0                // first case, count, verbose, sets
start:
    adr x0, vectors
    msr vbar_el1, x0
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 3)           // no SP alignment checks
    msr sctlr_el1, x0
    isb
    ldr x0, =STACK
    mov sp, x0
    adr x19, cfg
    ldr x20, [x19]
next:
    adr x19, cfg
    ldp x0, x21, [x19]
    add x21, x21, x0
    cmp x20, x21
    b.hs done
    adr x0, cur
    str x20, [x0]

    ldr x2, [x19, #24]
    adr x3, data
    mov x4, #SET_SIZE
    mul x5, x2, x4
    add x5, x3, x5
    add x5, x5, x20, lsl #6         // case descriptor
    ldr w6, [x5, #4]
    mul x6, x6, x4
    add x6, x3, x6                  // input set
    ldr x7, =FRAME_IN
    mov x8, #0
1:  ldr x9, [x6, x8]
    str x9, [x7, x8]
    add x8, x8, #8
    cmp x8, #SET_SIZE
    b.lo 1b

    ldr x10, =WINDOW                // seed the memory window from the set
    add x11, x7, #0x100
    mov x8, #0
2:  ldr x9, [x11, x8]
    str x9, [x10, x8]
    add x8, x8, #8
    cmp x8, #512
    b.lo 2b

    ldr w8, [x5, #12]               // register patches
    add x11, x5, #16
3:  cbz x8, 4f
    ldp x9, x12, [x11], #16
    str x12, [x7, x9, lsl #3]
    sub x8, x8, #1
    b 3b
4:  ldr w9, [x5]
    adr x12, slot
    str w9, [x12]
    ic ivau, x12
    dsb ish
    isb
    adr x12, exc
    stp xzr, xzr, [x12]
    ldr w9, [x5, #8]
    msr fpcr, x9
    msr fpsr, xzr
    ldr x9, [x7, #248]
    msr nzcv, x9
    clrex

    add x11, x7, #0x100
    ldp q0, q1, [x11]
    ldp q2, q3, [x11, #32]
    ldp q4, q5, [x11, #64]
    ldp q6, q7, [x11, #96]
    ldp q8, q9, [x11, #128]
    ldp q10, q11, [x11, #160]
    ldp q12, q13, [x11, #192]
    ldp q14, q15, [x11, #224]
    ldp q16, q17, [x11, #256]
    ldp q18, q19, [x11, #288]
    ldp q20, q21, [x11, #320]
    ldp q22, q23, [x11, #352]
    ldp q24, q25, [x11, #384]
    ldp q26, q27, [x11, #416]
    ldp q28, q29, [x11, #448]
    ldp q30, q31, [x11, #480]
    mov sp, x7
    ldp x0, x1, [sp]
    ldp x2, x3, [sp, #16]
    ldp x4, x5, [sp, #32]
    ldp x6, x7, [sp, #48]
    ldp x8, x9, [sp, #64]
    ldp x10, x11, [sp, #80]
    ldp x12, x13, [sp, #96]
    ldp x14, x15, [sp, #112]
    ldp x16, x17, [sp, #128]
    ldp x18, x19, [sp, #144]
    ldp x20, x21, [sp, #160]
    ldp x22, x23, [sp, #176]
    ldp x24, x25, [sp, #192]
    ldp x26, x27, [sp, #208]
    ldp x28, x29, [sp, #224]
    ldr x30, [sp, #240]
    add sp, sp, #0x1000
    b slot
5:  sub sp, sp, #0x400
    stp x0, x1, [sp]
    mov x0, #0
    b 7f
6:  sub sp, sp, #0x400
    stp x0, x1, [sp]
    mov x0, #1
7:  str x0, [sp, #288]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    add x0, sp, #0x400
    str x0, [sp, #248]
    mrs x0, nzcv
    str x0, [sp, #256]
    mrs x0, fpsr
    str x0, [sp, #264]
    adr x1, exc
    ldp x0, x2, [x1]
    stp x0, x2, [sp, #272]          // syndrome, exception count
    stp xzr, xzr, [sp, #296]
    stp xzr, xzr, [sp, #304]
    add x1, sp, #0x140
    stp q0, q1, [x1]
    stp q2, q3, [x1, #32]
    stp q4, q5, [x1, #64]
    stp q6, q7, [x1, #96]
    stp q8, q9, [x1, #128]
    stp q10, q11, [x1, #160]
    stp q12, q13, [x1, #192]
    stp q14, q15, [x1, #224]
    stp q16, q17, [x1, #256]
    stp q18, q19, [x1, #288]
    stp q20, q21, [x1, #320]
    stp q22, q23, [x1, #352]
    stp q24, q25, [x1, #384]
    stp q26, q27, [x1, #416]
    stp q28, q29, [x1, #448]
    stp q30, q31, [x1, #480]
    mov x22, sp
    ldr x0, =STACK
    mov sp, x0
    adr x19, cfg
    adr x0, cur
    ldr x20, [x0]
    ldr x23, =WINDOW
    ldr x24, =UART
    ldr x0, [x19, #16]
    cbnz x0, 10f

    ldr x0, =0xcbf29ce484222325     // hash the frame and the window
    ldr x1, =0x100000001b3
    mov x2, #0
8:  ldr x3, [x22, x2]
    eor x0, x0, x3
    mul x0, x0, x1
    add x2, x2, #8
    cmp x2, #OUT_SIZE
    b.lo 8b
    mov x2, #0
9:  ldr x3, [x23, x2]
    eor x0, x0, x3
    mul x0, x0, x1
    add x2, x2, #8
    cmp x2, #512
    b.lo 9b
    mov x2, #8
91: strb w0, [x24]
    lsr x0, x0, #8
    subs x2, x2, #1
    b.ne 91b
    b 12f

10: mov x2, #0                      // verbose: raw frame, then raw window
11: ldrb w3, [x22, x2]
    strb w3, [x24]
    add x2, x2, #1
    cmp x2, #OUT_SIZE
    b.lo 11b
    mov x2, #0
111: ldrb w3, [x23, x2]
    strb w3, [x24]
    add x2, x2, #1
    cmp x2, #512
    b.lo 111b
12: add x20, x20, #1
    b next

done:
    ldr w0, =0x84000008
    hvc #0
    b .

fatal:
    ldr x24, =UART
    mov w0, #'!'
    strb w0, [x24]
    b done

.ltorg

.balign 2048
vectors:
    .rept 4
    b fatal
    .balign 128
    .endr
    // Synchronous exception from the instruction under test. Record the
    // syndrome and resume after the slot.
    stp x0, x1, [sp, #-16]!
    adr x1, exc
    mrs x0, esr_el1
    str x0, [x1]
    ldr x0, [x1, #8]
    add x0, x0, #1
    str x0, [x1, #8]
    adr x0, slot + 4
    msr elr_el1, x0
    ldp x0, x1, [sp], #16
    eret
    .balign 128
    .rept 11
    b fatal
    .balign 128
    .endr

.balign 4096
slot:
    nop                             // instruction under test (isolated page for SMC)
    b 5b                            // fell through
    b 6b                            // branched to slot + 8
.balign 4096
cur: .quad 0
exc: .quad 0, 0
.balign 16
data:
