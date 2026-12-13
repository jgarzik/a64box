// SPDX-License-Identifier: GPL-3.0-only
// Multi-instruction / multi-block / fault / SMC differential runner (RISU-style).
// tools/risu appends input sets and 64-instruction program cases after this image.
// Each case loads full GPR/SIMD/NZCV/memory state, executes a 64-instruction
// sequence (including loops, branches, atomics, crypto, faults, and same-page SMC),
// and emits a 64-bit FNV-1a hash (or full state dump in verbose mode) over PL011.

.equ TEST_SP,   0x44000000
.equ FRAME_IN,  TEST_SP - 0x1000
.equ SCRATCH,   0x45000000
.equ STACK,     0x43000000
.equ UART,      0x09000000
.equ SET_SIZE,  0x300
.equ PROG_WORDS, 64
.equ PROG_BYTES, 256
.equ OUT_SIZE,  0x340

.text
    b start
    .long 0
    .quad 0x80000, 0, 2             // image size patched by tools/risu
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0
cfg:
    .quad 0, 0, 0, 0                // first_case, count, verbose, num_sets

start:
    adr x0, vectors
    msr vbar_el1, x0
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 3)           // no SP alignment fault on arbitrary SP
    msr sctlr_el1, x0
    isb
    ldr x0, =STACK
    mov sp, x0
    adr x19, cfg
    ldr x20, [x19]                  // case index
    adr x0, cur_case
    str x20, [x0]

next_case:
    adr x19, cfg
    ldp x0, x21, [x19]
    add x21, x21, x0
    cmp x20, x21
    b.hs done

    // Locate case descriptor: 8 bytes header (set_idx: u32, reserved: u32) + 256 bytes code = 264 bytes -> padded to 272 bytes
    ldr x2, [x19, #24]              // num_sets
    adr x3, data
    mov x4, #SET_SIZE
    mul x5, x2, x4
    add x5, x3, x5                  // base of cases
    mov x4, #272
    mul x6, x20, x4
    add x5, x5, x6                  // case descriptor ptr

    // Copy selected input set into FRAME_IN
    ldr w6, [x5]
    mov x4, #SET_SIZE
    mul x6, x6, x4
    add x6, x3, x6
    ldr x7, =FRAME_IN
    mov x8, #0
1:  ldr x9, [x6, x8]
    str x9, [x7, x8]
    add x8, x8, #8
    cmp x8, #SET_SIZE
    b.lo 1b

    // Seed scratch memory windows:
    //   SCRATCH + 0x000..0x200 (aligned base x26 = SCRATCH + 0x100)
    //   SCRATCH + 0xf00..0x1100 (cross-page base x27 = SCRATCH + 0xff8)
    ldr x10, =SCRATCH
    add x11, x7, #0x100
    mov x8, #0
2:  ldr x9, [x11, x8]
    str x9, [x10, x8]
    add x12, x10, #0xf00
    str x9, [x12, x8]
    add x8, x8, #8
    cmp x8, #512
    b.lo 2b

    // Pin deterministic architectural pointers in x24..x27:
    //   x24 = unmapped PA (triggers external data abort for fault-recover cases)
    //   x25 = code_page (for same-page SMC cases)
    //   x26 = SCRATCH + 0x100 (16-byte aligned RAM window)
    //   x27 = SCRATCH + 0xff8 (cross-page 4 KiB boundary window)
    movz x9, #0x0001, lsl #32
    str x9, [x7, #(24 * 8)]
    adr x9, code_page
    str x9, [x7, #(25 * 8)]
    ldr x9, =(SCRATCH + 0x100)
    str x9, [x7, #(26 * 8)]
    ldr x9, =(SCRATCH + 0xff8)
    str x9, [x7, #(27 * 8)]

    // Copy 64 instructions into code_page and flush I-cache
    add x11, x5, #16                // 16-byte header before 256-byte code
    adr x12, code_page
    mov x8, #0
3:  ldr x9, [x11, x8]
    str x9, [x12, x8]
    add x8, x8, #8
    cmp x8, #PROG_BYTES
    b.lo 3b
    ic iallu
    dsb ish
    isb

    // Reset exception log
    adr x12, exc_log
    stp xzr, xzr, [x12]
    msr far_el1, xzr
    msr fpcr, xzr
    msr fpsr, xzr
    ldr x9, [x7, #248]
    msr nzcv, x9
    clrex

    // Load V0..V31 and X0..X30, SP = TEST_SP, then branch into code_page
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
    b code_page

    .balign 4096
code_page:
    .fill PROG_WORDS, 4, 0xd503201f // 64 NOP slots patched per case
    b after_case
    .balign 4096

after_case:
    msr tpidr_el1, x0
    adr x0, out_buf
    stp x1, x2, [x0, #8]
    mrs x1, tpidr_el1
    str x1, [x0]
    mov x1, sp
    str x1, [x0, #248]              // test SP
    ldr x1, =STACK
    mov sp, x1
    stp x3, x4, [x0, #24]
    stp x5, x6, [x0, #40]
    stp x7, x8, [x0, #56]
    stp x9, x10, [x0, #72]
    stp x11, x12, [x0, #88]
    stp x13, x14, [x0, #104]
    stp x15, x16, [x0, #120]
    stp x17, x18, [x0, #136]
    stp x19, x20, [x0, #152]
    stp x21, x22, [x0, #168]
    stp x23, x24, [x0, #184]
    stp x25, x26, [x0, #200]
    stp x27, x28, [x0, #216]
    stp x29, x30, [x0, #232]
    mrs x1, nzcv
    str x1, [x0, #256]
    mrs x1, fpsr
    str x1, [x0, #264]
    adr x2, exc_log
    ldp x3, x4, [x2]
    stp x3, x4, [x0, #272]          // exc_count, exc_hash
    stp xzr, xzr, [x0, #288]
    str xzr, [x0, #304]
    add x1, x0, #0x140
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

    adr x19, cfg
    ldr x1, [x19, #16]              // verbose?
    cbnz x1, dump_verbose

    // FNV-1a 64-bit hash over out_buf (OUT_SIZE) + aligned window (512B) + cross-page window (512B)
    ldr x2, =0xcbf29ce484222325
    ldr x3, =0x100000001b3
    adr x4, out_buf
    mov x5, #OUT_SIZE
    bl fnv_range
    ldr x4, =SCRATCH
    mov x5, #512
    bl fnv_range
    ldr x4, =(SCRATCH + 0xf00)
    mov x5, #512
    bl fnv_range
    str x2, [sp, #-16]!
    mov x0, sp
    mov x1, #8
    bl write_uart
    add sp, sp, #16
    b step_next

dump_verbose:
    adr x0, out_buf
    mov x1, #OUT_SIZE
    bl write_uart
    ldr x0, =SCRATCH
    mov x1, #512
    bl write_uart
    ldr x0, =(SCRATCH + 0xf00)
    mov x1, #512
    bl write_uart

step_next:
    adr x19, cfg
    ldr x20, cur_case
    add x20, x20, #1
    adr x0, cur_case
    str x20, [x0]
    b next_case

done:
    movz x0, #0x8400, lsl #16
    movk x0, #8                     // PSCI SYSTEM_OFF
    hvc #0
    b .

fnv_range:
    cbz x5, 2f
1:  ldrb w6, [x4], #1
    eor x2, x2, x6
    mul x2, x2, x3
    subs x5, x5, #1
    b.ne 1b
2:  ret

write_uart:
    ldr x2, =UART
    cbz x1, 2f
1:  ldrb w3, [x0], #1
    strb w3, [x2]
    subs x1, x1, #1
    b.ne 1b
2:  ret

    .balign 2048
vectors:
    .rept 16
    b sync_handler
    .balign 128
    .endr

sync_handler:
    // Save scratch registers on harness stack via TPIDR_EL1 / SP_EL1
    // Note: test runs at EL1h with SP = TEST_SP, so use a fixed static save area.
    msr tpidr_el1, x0
    adr x0, exc_save
    stp x1, x2, [x0]
    stp x3, x4, [x0, #16]
    mrs x1, esr_el1
    mrs x2, far_el1
    mrs x3, elr_el1
    adr x4, code_page
    sub x4, x3, x4                  // offset inside code_page
    adr x0, exc_log
    ldp x1, x2, [x0]                // x1 = count, x2 = hash
    add x1, x1, #1
    // Fold ESR, FAR (only on aborts where FAR is architecturally defined), and ELR offset
    mrs x0, esr_el1
    eor x2, x2, x0
    movz x0, #0x01b3
    movk x0, #0x0100, lsl #32
    mul x2, x2, x0
    mrs x0, esr_el1
    lsr x0, x0, #26
    cmp x0, #0x20
    b.lo 3f
    cmp x0, #0x25
    b.hi 3f
    mrs x0, far_el1
    eor x2, x2, x0
    movz x0, #0x01b3
    movk x0, #0x0100, lsl #32
    mul x2, x2, x0
3:  eor x2, x2, x4
    movz x0, #0x01b3
    movk x0, #0x0100, lsl #32
    mul x2, x2, x0
    adr x0, exc_log
    stp x1, x2, [x0]
    // Advance ELR past faulting instruction if inside code_page (and count < 8).
    // SVC (EC == 0x15) already points ELR at the next instruction.
    cmp x1, #8
    b.hs 1f
    cmp x4, #PROG_BYTES
    b.hs 1f
    mrs x0, esr_el1
    lsr x0, x0, #26
    cmp x0, #0x15
    b.eq 2f
    add x3, x3, #4
    msr elr_el1, x3
    b 2f
1:  adr x3, after_case
    msr elr_el1, x3
2:  adr x0, exc_save
    ldp x1, x2, [x0]
    ldp x3, x4, [x0, #16]
    mrs x0, tpidr_el1
    eret

    .balign 16
cur_case:
    .quad 0
exc_log:
    .quad 0, 0
exc_save:
    .quad 0, 0, 0, 0
out_buf:
    .fill OUT_SIZE, 1, 0
    .ltorg
    .balign 16
data:
