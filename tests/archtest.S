// SPDX-License-Identifier: GPL-3.0-only
// Bare-metal architectural & SMP litmus suite executed identically on
// QEMU TCG and a64box (T0 interpreter, T1/T2 JIT, small-cache, optional KVM).
//
// Tests:
//   1. mmu_pan_tlbi:  stage-1 4K/2M MMU, FEAT_PAN + TLB flush, LDTR bypass,
//                     AT S1E1R ignoring PAN, SPAN=0 on exception, ERET PAN,
//                     ASID switch, TLBI VAE1, RO permission abort.
//   2. el0_irq_timer: EL0 SVC round-trip, GICv2 + virtual generic timer WFI IRQ.
//   3. crypto_vecs:   FIPS-197 AES-128 enc/dec (fused aese;aesmc & aesd;aesimc),
//                     PMULL/PMULL2, and FIPS-180-4 SHA-256("abc").
//   4. smp_litmus:    4-vCPU PSCI_CPU_ON, MP litmus, SB litmus (DMB ISH),
//                     contended LL/SC + LSE LDADDAL + CASAL, cross-vCPU
//                     TLBI VMALLE1IS shootdown, and SMC/reclamation checksum.

.arch armv8.2-a+crypto+lse

.equ UART,       0x09000000
.equ GICD,       0x08000000
.equ GICC,       0x08010000

.equ STACK0,     0x41000000
.equ STACK1,     0x41010000
.equ STACK2,     0x41020000
.equ STACK3,     0x41030000
.equ EL0_STACK,  0x40400f00

// Page tables (39-bit VA, 4 KiB granule -> L1, L2, L3)
.equ PT_L1_A1,   0x40300000
.equ PT_L2_A1,   0x40301000
.equ PT_L3_A1,   0x40302000
.equ PT_L1_A2,   0x40303000
.equ PT_L2_A2,   0x40304000
.equ PT_L3_A2,   0x40305000

// Test data physical pages
.equ PA_USER_A,  0x40500000
.equ PA_KERN,    0x40501000
.equ PA_RO,      0x40502000
.equ PA_USER_B,  0x40503000
.equ PA_EL0CODE, 0x40504000

// Test virtual addresses (in L3 table starting at 0x4040_0000)
.equ VA_USER,    0x40400000
.equ VA_KERN,    0x40401000
.equ VA_RO,      0x40402000
.equ VA_EL0CODE, 0x40404000

// Shared SMP state area (2 MiB identity-mapped Normal RAM)
.equ SMP_AREA,   0x40600000
.equ SMC_ARENA,  0x40800000

// PTE attribute helpers
.equ DESC_TABLE, 3
.equ DESC_BLOCK, (1 << 10) | (3 << 8) | 1           // AF=1, ISH, Block
.equ DESC_DEV,   (1 << 10) | (1 << 2) | 1           // AF=1, AttrIdx=1 (Device), Block
.equ DESC_PAGE,  (1 << 10) | (3 << 8) | 3           // AF=1, ISH, Page
.equ AP_USER_RW, (1 << 6)
.equ AP_KERN_RO, (2 << 6)
.equ AP_NG,      (1 << 11)

// Cross several interrupt polls to exercise in-VM execution. Re-read
// the same address after ASID changes and local or remote TLBI.
.macro warm_load
    ldr x13, [x1]                  // retain the first post-invalidation value
    mov x11, #0
    mov x14, #32768
.Lwarm\@:
    ldr x2, [x1]
    eor x10, x2, x13
    orr x11, x11, x10             // catch stale reads even between matching endpoints
    subs x14, x14, #1
    b.ne .Lwarm\@
    cbnz x11, fail_tlbi
.endm

.macro ldar_off reg, base, off
    add x15, \base, #\off
    ldar \reg, [x15]
.endm

.macro stlr_off reg, base, off
    add x15, \base, #\off
    stlr \reg, [x15]
.endm

// With 32 VA bits both granules start at L2. Identity-map the code and
// tables, then remap a page at 0x60000000 and read its last 4 KiB slice.
.macro check_granule tg, page, block
    ldr x4, =0x41800000
    ldr x5, =0x41810000
    ldr x0, =(0x40000000 | DESC_BLOCK)
    str x0, [x4, #((0x40000000 >> \block) * 8)]
    orr x0, x5, #DESC_TABLE
    str x0, [x4, #((0x60000000 >> \block) * 8)]
    ldr x0, =(0x42100000 | DESC_PAGE)
    str x0, [x5]
    ldr x0, =(0x42100000 + (1 << \page) - 8)
    str x4, [x0]
    ldr x0, =(0x42200000 + (1 << \page) - 8)
    str x5, [x0]
    dsb ishst

    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =((2 << 32) | (1 << 23) | (\tg << 14) | 0x3520)
    msr tcr_el1, x0
    msr ttbr0_el1, x4
    isb
    tlbi vmalle1
    dsb ish
    isb
    mrs x6, sctlr_el1
    orr x0, x6, #1
    msr sctlr_el1, x0
    isb

    ldr x1, =(0x60000000 + (1 << \page) - 8)
    warm_load
    mov x7, x13
    str xzr, [x5]
    dsb ishst
    mov x0, #(0x60000000 >> 12)
    tlbi vaae1, x0
    dsb ish
    isb
    ldr x0, =(0x42200000 | DESC_PAGE)
    str x0, [x5]
    dsb ishst
    isb
    warm_load
    msr sctlr_el1, x6
    isb
    cmp x7, x4
    b.ne fail_tlbi
    cmp x13, x5
    b.ne fail_tlbi
.endm

.text
    b start
    .long 0
    .quad 0x80000, 0, 2             // image size patched by tools/archtest
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0

start:
    adr x0, vectors
    msr vbar_el1, x0
    mov x0, #(3 << 20)              // enable FP/SIMD/Crypto at EL0 & EL1
    msr cpacr_el1, x0
    isb
    ldr x0, =STACK0
    mov sp, x0

    bl test_guest_debug
    check_granule 2, 14, 25
    check_granule 1, 16, 29
    bl test_mmu_pan_tlbi
    bl test_el0_irq_timer
    bl test_crypto_vecs
    bl test_smp_litmus

    adr x0, msg_all_done
    bl print_str

power_off:
    movz x0, #0x8400, lsl #16
    movk x0, #8                     // PSCI SYSTEM_OFF
    hvc #0
    b .

fail:
    // x0 = failure label string
    bl print_str
    b power_off

// Run one EL0 instruction. The synchronous vector records the exception
// and returns to EL1, even if a missed debug event falls through to SVC.
.macro debug_el0 syndrome, step=0, bp=0
.if \bp
    adr x0, .Lprobe\@
    msr dbgbvr0_el1, x0
    mov x0, #0x1e5                  // instruction address, EL0
    msr dbgbcr0_el1, x0
    isb
.endif
    adr x0, el0_return_pc
    adr x1, .Lresume\@
    str x1, [x0]
    adr x0, .Lprobe\@
    msr elr_el1, x0
    mov x0, #(\step << 21)
    msr spsr_el1, x0
    eret
.Lprobe\@:
    str x8, [x9]
    svc #0
.Lresume\@:
    adr x0, last_exc
    ldr x0, [x0]
    ldr x1, =\syndrome
    cmp x0, x1
    b.ne fail_debug
.endm

test_guest_debug:
    msr oslar_el1, xzr
    ldr x9, =0x41010000
    mov x8, #42
    str xzr, [x9]
    msr dbgwvr0_el1, x9
    mov x0, #0x1ff5                 // all bytes, EL0 writes
    msr dbgwcr0_el1, x0
    mov x0, #0x8000
    msr mdscr_el1, x0
    isb
    debug_el0 0xd2000062
    mrs x0, far_el1
    cmp x0, x9
    b.ne fail_debug
    ldr x0, [x9]
    cbnz x0, fail_debug
    msr dbgwcr0_el1, xzr

    debug_el0 0xc2000022, 0, 1
    ldr x0, [x9]
    cbnz x0, fail_debug
    msr dbgbcr0_el1, xzr

    mov x0, #1
    msr mdscr_el1, x0
    isb
    debug_el0 0xca000022
    ldr x0, [x9]
    cbnz x0, fail_debug
    debug_el0 0xcb000022, 1
    msr mdscr_el1, xzr
    isb
    ldr x0, [x9]
    cmp x0, x8
    b.ne fail_debug
    ret
fail_debug:
    adr x0, msg_f_debug
    b fail
msg_f_debug: .asciz "FAIL guest_debug\n"
.balign 4

// ===========================================================================
// Helper: zero 4 KiB page at x0
// ===========================================================================
zero_page:
    mov x1, #256
1:  stp xzr, xzr, [x0], #16
    subs x1, x1, #1
    b.ne 1b
    ret

// ===========================================================================
// Build shared stage-1 page tables (ASID 1 and ASID 2)
// ===========================================================================
setup_tables:
    stp x29, x30, [sp, #-16]!
    ldr x0, =PT_L1_A1
    bl zero_page
    ldr x0, =PT_L2_A1
    bl zero_page
    ldr x0, =PT_L3_A1
    bl zero_page
    ldr x0, =PT_L1_A2
    bl zero_page
    ldr x0, =PT_L2_A2
    bl zero_page
    ldr x0, =PT_L3_A2
    bl zero_page

    // Populate physical test pages
    ldr x0, =PA_USER_A
    ldr x1, =0x1122334455667788
    str x1, [x0]
    ldr x0, =PA_KERN
    ldr x1, =0xaabbccddeeff0011
    str x1, [x0]
    ldr x0, =PA_RO
    ldr x1, =0x5555aaaa5555aaaa
    str x1, [x0]
    ldr x0, =PA_USER_B
    ldr x1, =0xdeadbeefcafebabe
    str x1, [x0]

    // Copy tiny EL0 snippet (`mrs x10, dczid_el0; svc #0x5a; b .`) into PA_EL0CODE
    ldr x0, =PA_EL0CODE
    adr x1, el0_snippet
    ldp w2, w3, [x1]
    stp w2, w3, [x0]
    ldr w2, [x1, #8]
    str w2, [x0, #8]

    // Helper: populate L1/L2 for both ASID 1 and ASID 2:
    //   L1[0] (0x0000_0000..0x4000_0000): 1 GiB Device block
    //   L1[1] (0x4000_0000..0x8000_0000): table -> L2
    //   L2[0..16]: 2 MiB Normal RWX identity blocks (0x4000_0000..0x4200_0000),
    //              except L2[2] (0x4040_0000) -> L3 table!
    ldr x10, =PT_L1_A1
    ldr x11, =PT_L2_A1
    ldr x12, =PT_L3_A1
    bl fill_l1_l2

    ldr x10, =PT_L1_A2
    ldr x11, =PT_L2_A2
    ldr x12, =PT_L3_A2
    bl fill_l1_l2

    // ASID 1 L3 entries (non-global for VA_USER so ASID switch isolates it):
    ldr x12, =PT_L3_A1
    ldr x0, =(PA_USER_A | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12, #(0 * 8)]         // VA_USER -> PA_USER_A
    ldr x0, =(PA_KERN | DESC_PAGE)
    str x0, [x12, #(1 * 8)]         // VA_KERN -> PA_KERN (kernel-only RW)
    ldr x0, =(PA_RO | DESC_PAGE | AP_KERN_RO)
    str x0, [x12, #(2 * 8)]         // VA_RO -> PA_RO (kernel RO)
    // VA_EL0CODE (index 4): User RO+Exec (AP=0b11 -> bit 6 & bit 7 set, UXN=0)
    ldr x0, =(PA_EL0CODE | DESC_PAGE | AP_USER_RW | AP_KERN_RO)
    str x0, [x12, #(4 * 8)]

    // ASID 2 L3 entry: VA_USER -> PA_USER_B (distinct physical page!)
    ldr x12, =PT_L3_A2
    ldr x0, =(PA_USER_B | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12, #(0 * 8)]

    dsb ish
    ldp x29, x30, [sp], #16
    ret

fill_l1_l2:
    // L1[0] = 0x0000_0000 Device block
    ldr x0, =DESC_DEV
    str x0, [x10, #0]
    // L1[1] = L2 table
    orr x0, x11, #DESC_TABLE
    str x0, [x10, #8]
    // L2[0..16] = 2 MiB identity blocks for 0x4000_0000..0x4200_0000
    mov x1, #0
    ldr x2, =0x40000000
1:  ldr x3, =DESC_BLOCK
    orr x0, x2, x3
    str x0, [x11, x1, lsl #3]
    add x2, x2, #0x200000
    add x1, x1, #1
    cmp x1, #16
    b.lo 1b
    // Override L2[2] (0x4040_0000..0x4060_0000) with L3 table
    orr x0, x12, #DESC_TABLE
    str x0, [x11, #(2 * 8)]
    ret

enable_mmu_asid1:
    // MAIR: Attr0 = Normal WBWA (0xff), Attr1 = Device-nGnRnE (0x00)
    mov x0, #0xff
    msr mair_el1, x0
    // TCR: T0SZ=25 (39-bit), TG0=0 (4K), SH0=3 (ISH), ORGN0=1, IRGN0=1,
    //      EPD1=1 (disable TTBR1), IPS=2 (40-bit), AS=1 (16-bit ASID)
    ldr x0, =((1 << 36) | (2 << 32) | (1 << 23) | (3 << 12) | (1 << 10) | (1 << 8) | 25)
    msr tcr_el1, x0
    ldr x0, =((1 << 48) | PT_L1_A1)
    msr ttbr0_el1, x0
    msr ttbr1_el1, xzr
    isb
    tlbi vmalle1
    dsb ish
    isb
    mrs x0, sctlr_el1
    orr x0, x0, #1                  // M=1 (MMU on)
    bic x0, x0, #(1 << 23)          // SPAN=0 (set PAN=1 on exception entry)
    msr sctlr_el1, x0
    isb
    ret

// ===========================================================================
// TEST 1: MMU, FEAT_PAN (TLB flush, LDTR bypass, AT S1E1R, SPAN, ERET),
//         ASID switch, TLBI VAE1, RO permission abort
// ===========================================================================
test_mmu_pan_tlbi:
    stp x29, x30, [sp, #-16]!
    bl setup_tables
    bl enable_mmu_asid1

    // 1a: With PAN=0, EL1 reads VA_USER cleanly (populates EL1 data TLB).
    msr pan, #0
    ldr x1, =VA_USER
    warm_load
    ldr x3, =0x1122334455667788
    cmp x2, x3
    b.ne fail_pan_read0

    // 1b: Enable PAN=1 -> EL1 read of ALREADY-CACHED VA_USER MUST fault
    //     with EC=0x25, DFSC=0x0f (L3 permission fault), FAR=VA_USER.
    adr x0, last_exc
    stp xzr, xzr, [x0]
    str xzr, [x0, #16]
    msr pan, #1
    ldr x1, =VA_USER
    ldr x2, [x1]                    // expects fault; handler skips insn
    adr x0, last_exc
    ldp x3, x4, [x0]                // x3=esr, x4=far
    lsr x5, x3, #26
    cmp x5, #0x25
    b.ne fail_pan_fault
    and x5, x3, #0x3f
    cmp x5, #0x0f
    b.ne fail_pan_fault
    cmp x4, x1
    b.ne fail_pan_fault

    // 1c: With PAN=1, LDTR from EL1 bypasses PAN and reads VA_USER cleanly!
    ldr x1, =VA_USER
    ldtr x2, [x1]
    ldr x3, =0x1122334455667788
    cmp x2, x3
    b.ne fail_pan_ldtr

    // 1d: With PAN=1, kernel-only VA_KERN is still readable by EL1!
    ldr x1, =VA_KERN
    ldr x2, [x1]
    ldr x3, =0xaabbccddeeff0011
    cmp x2, x3
    b.ne fail_pan_kern

    // 1e: With PAN=1, AT S1E1R on VA_USER ignores PAN under ARMv8.1 FEAT_PAN.
    ldr x1, =VA_USER
    at s1e1r, x1
    mrs x2, par_el1
    tst x2, #1
    b.ne fail_pan_at
    ldr x3, =0x0000fffffffff000
    and x2, x2, x3
    ldr x3, =PA_USER_A
    cmp x2, x3
    b.ne fail_pan_at

    // 1e2: With PAN=1, DC IVAC ignores PAN (succeeds), while DC ZVA enforces PAN
    //      and raises a Data Abort (EC=0x25, CM=0, WnR=1, DFSC=0x0f, FAR=VA_USER).
    adr x0, last_exc
    stp xzr, xzr, [x0]
    ldr x1, =VA_USER
    dc ivac, x1
    adr x0, last_exc
    ldr x3, [x0]
    cbnz x3, fail_pan_dc

    adr x0, last_exc
    stp xzr, xzr, [x0]
    ldr x1, =VA_USER
    dc zva, x1                      // expects PAN permission abort
    adr x0, last_exc
    ldp x3, x4, [x0]
    lsr x5, x3, #26
    cmp x5, #0x25
    b.ne fail_pan_dc
    tst x3, #(1 << 8)               // CM must be 0 for DC ZVA
    b.ne fail_pan_dc
    tst x3, #(1 << 6)               // WnR must be 1
    b.eq fail_pan_dc
    and x5, x3, #0x3f
    cmp x5, #0x0f
    b.ne fail_pan_dc
    cmp x4, x1
    b.ne fail_pan_dc

    // 1e3: Write-only OSLAR_EL1 read, out-of-range DBGBVR6/DBGWVR4, and unallocated
    //      CRm=0 ID-space read must each raise Undefined (ESR = 0x0200_0000).
    ldr x6, =0x02000000
    adr x0, last_exc
    stp xzr, xzr, [x0]
    mrs x2, s2_0_c1_c0_4            // OSLAR_EL1 (write-only)
    ldr x3, [x0]
    cmp x3, x6
    b.ne fail_sysreg_ud

    stp xzr, xzr, [x0]
    mrs x2, s2_0_c0_c6_4            // DBGBVR6_EL1 (BRPs=5 -> only 0..5)
    ldr x3, [x0]
    cmp x3, x6
    b.ne fail_sysreg_ud

    stp xzr, xzr, [x0]
    mrs x2, s2_0_c0_c4_6            // DBGWVR4_EL1 (WRPs=3 -> only 0..3)
    ldr x3, [x0]
    cmp x3, x6
    b.ne fail_sysreg_ud

    stp xzr, xzr, [x0]
    mrs x2, s3_0_c0_c0_1            // unallocated CRm=0 op2=1
    ldr x3, [x0]
    cmp x3, x6
    b.ne fail_sysreg_ud

    // 1f: SPAN=0 sets PAN=1 on SVC entry, saving old PAN=0 in SPSR[22],
    //     and ERET restores PAN=0.
    msr pan, #0
    adr x0, last_exc
    str xzr, [x0, #16]              // clear recorded_pan
    svc #1
    mrs x2, pan
    cbnz x2, fail_pan_eret          // ERET must restore PAN=0
    adr x0, last_exc
    ldr x3, [x0, #16]               // handler recorded (handler_pan | spsr_pan<<1)
    cmp x3, #1                      // handler saw PAN=1, SPSR.PAN=0
    b.ne fail_pan_span

    // 1g: ASID switch: ASID 2 reads PA_USER_B, ASID 1 reads PA_USER_A.
    ldr x0, =((2 << 48) | PT_L1_A2)
    msr ttbr0_el1, x0
    isb
    ldr x1, =VA_USER
    warm_load
    ldr x3, =0xdeadbeefcafebabe
    cmp x2, x3
    b.ne fail_asid

    ldr x0, =((1 << 48) | PT_L1_A1)
    msr ttbr0_el1, x0
    isb
    warm_load
    ldr x3, =0x1122334455667788
    cmp x2, x3
    b.ne fail_asid

    // 1h: Remap VA_USER in ASID 1 to PA_USER_B and invalidate via TLBI VAE1.
    ldr x12, =PT_L3_A1
    ldr x0, =(PA_USER_B | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12]
    dsb ish
    ldr x0, =((1 << 48) | (VA_USER >> 12))
    tlbi vae1, x0
    dsb ish
    isb
    ldr x1, =VA_USER
    warm_load
    ldr x3, =0xdeadbeefcafebabe
    cmp x2, x3
    b.ne fail_tlbi

    // Restore VA_USER -> PA_USER_A for EL0 stack use in Test 2.
    ldr x0, =(PA_USER_A | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12]
    dsb ish
    tlbi vmalle1
    dsb ish
    isb

    // 1i: Store to RO page VA_RO must fault with EC=0x25, WnR=1, DFSC=0x0f.
    adr x0, last_exc
    stp xzr, xzr, [x0]
    ldr x1, =VA_RO
    str xzr, [x1]                   // expects fault
    adr x0, last_exc
    ldp x3, x4, [x0]
    lsr x5, x3, #26
    cmp x5, #0x25
    b.ne fail_ro
    tst x3, #(1 << 6)               // WnR
    b.eq fail_ro
    and x5, x3, #0x3f
    cmp x5, #0x0f
    b.ne fail_ro

    adr x0, msg_pass_mmu
    bl print_str
    ldp x29, x30, [sp], #16
    ret

fail_pan_read0: adr x0, msg_f_pan0; b fail
fail_pan_fault: adr x0, msg_f_pan1; b fail
fail_pan_ldtr:  adr x0, msg_f_ldtr; b fail
fail_pan_kern:  adr x0, msg_f_kern; b fail
fail_pan_at:    adr x0, msg_f_at;   b fail
fail_pan_dc:    adr x0, msg_f_dc;   b fail
fail_sysreg_ud: adr x0, msg_f_sru;  b fail
fail_pan_eret:  adr x0, msg_f_eret; b fail
fail_pan_span:  adr x0, msg_f_span; b fail
fail_asid:      adr x0, msg_f_asid; b fail
fail_tlbi:      adr x0, msg_f_tlbi; b fail
fail_ro:        adr x0, msg_f_ro;   b fail

// ===========================================================================
// TEST 2: EL0 SVC round-trip + GICv2 / Virtual Generic Timer WFI IRQ
// ===========================================================================
test_el0_irq_timer:
    stp x29, x30, [sp, #-16]!

    // 2a: Drop to EL0 at VA_EL0CODE (`mrs x10, dczid_el0; svc #0x5a`) twice:
    //     first with SCTLR_EL1.DZE=0 (DZP=1 -> 0x14), then with DZE=1 (DZP=0 -> 0x04).
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 14)          // DZE=0
    msr sctlr_el1, x0
    isb
    ldr x0, =EL0_STACK
    msr sp_el0, x0
    ldr x0, =VA_EL0CODE
    msr elr_el1, x0
    mov x0, #0                      // EL0t, DAIF=0, PAN=0
    msr spsr_el1, x0
    mov x10, #0
    adr x1, el0_return_pc
    adr x2, after_el0_dze0
    str x2, [x1]
    eret

after_el0_dze0:
    adr x0, last_exc
    ldr x1, [x0]
    lsr x2, x1, #26
    cmp x2, #0x15                   // SVC from AArch64
    b.ne fail_el0
    and x2, x1, #0xffff
    cmp x2, #0x5a
    b.ne fail_el0
    cmp x10, #0x14                  // DZP=1, BS=4
    b.ne fail_dczid

    mrs x0, sctlr_el1
    orr x0, x0, #(1 << 14)          // DZE=1
    msr sctlr_el1, x0
    isb
    ldr x0, =EL0_STACK
    msr sp_el0, x0
    ldr x0, =VA_EL0CODE
    msr elr_el1, x0
    mov x0, #0
    msr spsr_el1, x0
    mov x10, #0
    adr x1, el0_return_pc
    adr x2, after_el0
    str x2, [x1]
    eret

after_el0:
    adr x0, last_exc
    ldr x1, [x0]
    lsr x2, x1, #26
    cmp x2, #0x15                   // SVC from AArch64
    b.ne fail_el0
    and x2, x1, #0xffff
    cmp x2, #0x5a
    b.ne fail_el0
    cmp x10, #0x04                  // DZP=0, BS=4
    b.ne fail_dczid

    // 2b: Configure GICv2 for PPI 27 (virtual timer) and wait via WFI.
    ldr x0, =GICD
    mov w1, #1
    str w1, [x0, #0x000]            // GICD_CTLR = Enable
    mov w1, #(1 << 27)
    str w1, [x0, #0x100]            // GICD_ISENABLER0 |= bit 27
    ldr x0, =GICC
    mov w1, #0xf0
    str w1, [x0, #0x004]            // GICC_PMR = 0xf0
    mov w1, #1
    str w1, [x0, #0x000]            // GICC_CTLR = Enable

    adr x0, irq_seen
    str xzr, [x0]
    mov x0, #20000
    msr cntv_tval_el0, x0
    mov x0, #1                      // ENABLE=1, IMASK=0
    msr cntv_ctl_el0, x0
    isb
    wfi                             // wakes on pending PPI 27 even with DAIF.I masked
    msr daifclr, #2                 // unmask IRQ (no lost-wakeup race if timer already fired)
    isb
    msr daifset, #2                 // mask IRQ again

    adr x0, irq_seen
    ldr x1, [x0]
    cmp x1, #27
    b.ne fail_timer

    adr x0, msg_pass_el0
    bl print_str
    ldp x29, x30, [sp], #16
    ret

fail_el0:   adr x0, msg_f_el0; b fail
fail_dczid: adr x0, msg_f_dczid; b fail
fail_timer: adr x0, msg_f_tmr; b fail

el0_snippet:
    mrs x10, dczid_el0
    svc #0x5a
    b .

// ===========================================================================
// TEST 3: ARMv8 Crypto (FIPS-197 AES-128 enc/dec with fused aese;aesmc,
//         PMULL/PMULL2, and FIPS-180-4 SHA-256("abc"))
// ===========================================================================
test_crypto_vecs:
    stp x29, x30, [sp, #-16]!

    // Run AES-128 encryption 4 times in a loop so Cranelift compiles and
    // executes the fused `aese; aesmc` and `aesd; aesimc` pairs!
    mov x19, #4
aes_loop:
    adr x0, aes_pt
    ldr q0, [x0]
    adr x1, aes_rkeys
    ldp q1, q2, [x1, #0]
    ldp q3, q4, [x1, #32]
    ldp q5, q6, [x1, #64]
    ldp q7, q8, [x1, #96]
    ldp q9, q10, [x1, #128]
    ldr q11, [x1, #160]

    aese v0.16b, v1.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v2.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v3.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v4.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v5.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v6.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v7.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v8.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v9.16b
    aesmc v0.16b, v0.16b
    aese v0.16b, v10.16b
    eor v0.16b, v0.16b, v11.16b

    // Verify ciphertext == FIPS-197 expected
    adr x0, aes_ct
    ldr q12, [x0]
    eor v13.16b, v0.16b, v12.16b
    umov x2, v13.d[0]
    umov x3, v13.d[1]
    orr x2, x2, x3
    cbnz x2, fail_aes

    // Decrypt back to plaintext using fused `aesd; aesimc`
    aesimc v10.16b, v10.16b
    aesimc v9.16b, v9.16b
    aesimc v8.16b, v8.16b
    aesimc v7.16b, v7.16b
    aesimc v6.16b, v6.16b
    aesimc v5.16b, v5.16b
    aesimc v4.16b, v4.16b
    aesimc v3.16b, v3.16b
    aesimc v2.16b, v2.16b

    aesd v0.16b, v11.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v10.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v9.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v8.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v7.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v6.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v5.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v4.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v3.16b
    aesimc v0.16b, v0.16b
    aesd v0.16b, v2.16b
    eor v0.16b, v0.16b, v1.16b

    adr x0, aes_pt
    ldr q12, [x0]
    eor v13.16b, v0.16b, v12.16b
    umov x2, v13.d[0]
    umov x3, v13.d[1]
    orr x2, x2, x3
    cbnz x2, fail_aes

    subs x19, x19, #1
    b.ne aes_loop

    // PMULL / PMULL2 check: (x^63 + 1) * (x^63 + 1) = x^126 + 1
    ldr x2, =0x8000000000000001
    dup v1.2d, x2
    pmull v0.1q, v1.1d, v1.1d
    pmull2 v2.1q, v1.2d, v1.2d
    umov x3, v0.d[0]
    umov x4, v0.d[1]
    cmp x3, #1
    b.ne fail_pmull
    ldr x5, =0x4000000000000000
    cmp x4, x5
    b.ne fail_pmull
    eor v3.16b, v0.16b, v2.16b
    umov x3, v3.d[0]
    umov x4, v3.d[1]
    orr x3, x3, x4
    cbnz x3, fail_pmull

    // SHA-256("abc") single-block compression using sha256h/h2/su0/su1
    adr x0, sha256_iv
    ldp q0, q1, [x0]                // q0=abcd, q1=efgh
    mov v20.16b, v0.16b             // save init abcd
    mov v21.16b, v1.16b             // save init efgh
    adr x0, sha256_msg
    ldp q4, q5, [x0]                // W0..W3, W4..W7
    ldp q6, q7, [x0, #32]           // W8..W11, W12..W15
    adr x1, sha256_k
    mov x2, #0                      // chunk 0..15
sha_loop:
    ldr q10, [x1], #16              // K[4*chunk..4*chunk+3]
    add v10.4s, v10.4s, v4.4s       // W + K
    mov v3.16b, v0.16b
    sha256h q0, q1, v10.4s
    sha256h2 q1, q3, v10.4s
    // Advance schedule: next = sha256su1(sha256su0(W0, W1), W2, W3)
    sha256su0 v4.4s, v5.4s
    sha256su1 v4.4s, v6.4s, v7.4s
    mov v11.16b, v4.16b
    mov v4.16b, v5.16b
    mov v5.16b, v6.16b
    mov v6.16b, v7.16b
    mov v7.16b, v11.16b
    add x2, x2, #1
    cmp x2, #16
    b.lo sha_loop

    add v0.4s, v0.4s, v20.4s
    add v1.4s, v1.4s, v21.4s
    adr x0, sha256_expect
    ldp q12, q13, [x0]
    eor v14.16b, v0.16b, v12.16b
    eor v15.16b, v1.16b, v13.16b
    orr v14.16b, v14.16b, v15.16b
    umov x2, v14.d[0]
    umov x3, v14.d[1]
    orr x2, x2, x3
    cbnz x2, fail_sha

    adr x0, msg_pass_crypto
    bl print_str
    ldp x29, x30, [sp], #16
    ret

fail_aes:   adr x0, msg_f_aes; b fail
fail_pmull: adr x0, msg_f_pmu; b fail
fail_sha:   adr x0, msg_f_sha; b fail

// ===========================================================================
// TEST 4: 4-vCPU SMP Litmus (MP + SB), Contended LL/SC & LSE Atomics,
//         Cross-vCPU TLBI VMALLE1IS Shootdown, and SMC/Code-Cache Reclaim
// ===========================================================================
// SMP_AREA offsets:
//   +0x00: ready_mask (atomic u64, bits 1..3 set by secondaries)
//   +0x08: phase      (u64: 1=atomics, 2=MP, 3=SB, 4=TLBI, 5=exit)
//   +0x10: done_cnt   (atomic u64)
//   +0x18: llsc_cnt   (u64)
//   +0x20: ldadd_cnt  (u64)
//   +0x28: cas_cnt    (u64)
//   +0x40: mp_data    (u64)
//   +0x48: mp_flag    (u64)
//   +0x50: mp_ack     (u64)
//   +0x58: mp_fail    (u64)
//   +0x80: sb_x       (u64)
//   +0x88: sb_y       (u64)
//   +0x90: sb_r0      (u64)
//   +0x98: sb_r1      (u64)
//   +0xa0: sb_go      (u64)
//   +0xa8: sb_done1   (u64)
//   +0xb0: tlbi_step  (u64: 1=v1 cached old, 2=v0 remapped+TLBI, 3=v1 read new)
//   +0xb8: tlbi_val   (u64)

.equ SMP_ITERS, 1500

test_smp_litmus:
    stp x29, x30, [sp, #-16]!
    ldr x19, =SMP_AREA
    mov x0, x19
    mov x1, #16
1:  stp xzr, xzr, [x0], #16
    subs x1, x1, #1
    b.ne 1b
    dsb ish

    // Bring up vCPUs 1, 2, 3 via PSCI_CPU_ON (0xc400_0003)
    mov x20, #1
2:  movz x0, #0xc400, lsl #16
    movk x0, #3
    mov x1, x20                     // target_cpu = 1..3
    adr x2, secondary_entry         // entry_point_address (PA == VA)
    mov x3, x20                     // context_id = vcpu_id
    hvc #0
    cbnz x0, fail_psci
    add x20, x20, #1
    cmp x20, #4
    b.lo 2b

    // Wait until bits 1, 2, 3 are set in ready_mask (== 0xe)
3:  ldar_off x0, x19, 0x00
    cmp x0, #0xe
    b.ne 3b

    // --- Phase 1: 4-vCPU contended LL/SC + LSE LDADDAL + CASAL ---
    mov x0, #1
    stlr_off x0, x19, 0x08          // phase = 1
    bl do_contended_atomics
4:  ldar_off x0, x19, 0x10
    cmp x0, #4
    b.ne 4b
    ldr x1, [x19, #0x18]
    ldr x2, [x19, #0x20]
    ldr x3, [x19, #0x28]
    ldr x4, =(4 * SMP_ITERS)
    cmp x1, x4
    b.ne fail_llsc
    cmp x2, x4
    b.ne fail_lse
    cmp x3, x4
    b.ne fail_cas

    // --- Phase 2: Message Passing (MP) litmus (vCPU 0 writer, vCPU 1 reader) ---
    mov x0, #2
    stlr_off x0, x19, 0x08          // phase = 2
    mov x20, #1
mp_w_loop:
    str x20, [x19, #0x40]           // mp_data = iter
    stlr_off x20, x19, 0x48         // release mp_flag = iter
5:  ldar_off x1, x19, 0x50          // wait mp_ack == iter
    cmp x1, x20
    b.ne 5b
    add x20, x20, #1
    cmp x20, #SMP_ITERS
    b.le mp_w_loop
    ldr x0, [x19, #0x58]
    cbnz x0, fail_mp

    // --- Phase 3: Store Buffering (SB) litmus with DMB ISH (v0 & v1) ---
    mov x0, #3
    stlr_off x0, x19, 0x08          // phase = 3
    mov x20, #1
sb_0_loop:
    str xzr, [x19, #0x80]           // sb_x = 0
    str xzr, [x19, #0x88]           // sb_y = 0
    dmb ish
    stlr_off x20, x19, 0xa0         // release sb_go = iter
    mov x1, #1
    str x1, [x19, #0x80]            // x = 1
    dmb ish
    ldr x2, [x19, #0x88]            // r0 = y
6:  ldar_off x3, x19, 0xa8          // wait sb_done1 == iter
    cmp x3, x20
    b.ne 6b
    ldr x4, [x19, #0x98]            // r1 = x (read by v1)
    orr x5, x2, x4
    cbz x5, fail_sb                 // (0, 0) forbidden under DMB ISH!
    add x20, x20, #1
    cmp x20, #SMP_ITERS
    b.le sb_0_loop

    // --- Phase 4: Cross-vCPU TLBI VMALLE1IS shootdown ---
    // Ensure VA_USER maps to PA_USER_A initially.
    ldr x12, =PT_L3_A1
    ldr x0, =(PA_USER_A | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12]
    dsb ish
    tlbi vmalle1is
    dsb ish
    isb
    mov x0, #4
    stlr_off x0, x19, 0x08          // phase = 4
    // Wait for vCPU 1 to cache VA_USER -> PA_USER_A (tlbi_step == 1)
7:  ldar_off x0, x19, 0xb0
    cmp x0, #1
    b.ne 7b
    // Remap VA_USER -> PA_USER_B and broadcast TLBI VMALLE1IS
    ldr x0, =(PA_USER_B | DESC_PAGE | AP_USER_RW | AP_NG)
    str x0, [x12]
    dsb ish
    tlbi vmalle1is
    dsb ish
    mov x0, #2
    stlr_off x0, x19, 0xb0          // signal v1 to re-read VA_USER
8:  ldar_off x0, x19, 0xb0
    cmp x0, #3
    b.ne 8b
    ldr x1, [x19, #0xb8]
    ldr x2, =0xdeadbeefcafebabe
    cmp x1, x2
    b.ne fail_tlbi_is

    // Release secondaries to PSCI_CPU_OFF
    mov x0, #5
    stlr_off x0, x19, 0x08

    // --- Phase 5: SMC + JIT code-cache reclamation stress (400 stubs) ---
    // Generates 400 stubs (`movz x0, #i; ret`) across 25 pages in SMC_ARENA,
    // invokes each 4 times (entering JIT and churning code cache), and sums x0.
    ldr x21, =SMC_ARENA
    mov x22, #0                     // sum
    mov x23, #1                     // i = 1..400
smc_loop:
    // Spread across 16 pages so every stub allocates fresh JIT code
    and x0, x23, #15
    lsl x0, x0, #12
    add x24, x21, x0
    // movz x0, #i (0xd2800000 | (i << 5)); ret (0xd65f03c0)
    ldr w1, =0xd2800000
    orr w1, w1, w23, lsl #5
    ldr w2, =0xd65f03c0
    stp w1, w2, [x24]
    dc cvau, x24
    dsb ish
    ic ivau, x24
    dsb ish
    isb
    blr x24
    add x22, x22, x0
    add x23, x23, #1
    cmp x23, #400
    b.le smc_loop

    ldr x0, =80200                  // 400 * 401 / 2
    cmp x22, x0
    b.ne fail_smc

    adr x0, msg_pass_smp
    bl print_str
    ldp x29, x30, [sp], #16
    ret

fail_psci:    adr x0, msg_f_psci; b fail
fail_llsc:    adr x0, msg_f_llsc; b fail
fail_lse:     adr x0, msg_f_lse;  b fail
fail_cas:     adr x0, msg_f_cas;  b fail
fail_mp:      adr x0, msg_f_mp;   b fail
fail_sb:      adr x0, msg_f_sb;   b fail
fail_tlbi_is: adr x0, msg_f_tis;  b fail
fail_smc:     adr x0, msg_f_smc;  b fail

// Secondary vCPU entry (x0 = vcpu_id 1..3)
secondary_entry:
    mov x21, x0
    adr x1, vectors
    msr vbar_el1, x1
    mov x1, #(3 << 20)
    msr cpacr_el1, x1
    // Select per-vCPU stack
    ldr x1, =STACK0
    add x1, x1, x21, lsl #16
    mov sp, x1
    // Turn on MMU with shared ASID 1 page tables
    bl enable_mmu_asid1

    ldr x19, =SMP_AREA
    mov x1, #1
    lsl x1, x1, x21
    add x2, x19, #0x00
    ldsetal x1, xzr, [x2]           // mark this vCPU ready

    // Wait for phase 1 (contended atomics)
1:  ldar_off x0, x19, 0x08
    cmp x0, #1
    b.lo 1b
    bl do_contended_atomics

    // Only vCPU 1 participates in MP, SB, and TLBI shootdown
    cmp x21, #1
    b.ne sec_wait_exit

    // Phase 2: MP reader
2:  ldar_off x0, x19, 0x08
    cmp x0, #2
    b.lo 2b
    mov x20, #1
mp_r_loop:
3:  ldar_off x1, x19, 0x48          // acquire mp_flag
    cmp x1, x20
    b.ne 3b
    ldr x2, [x19, #0x40]            // read mp_data
    cmp x2, x20
    b.eq 4f
    mov x3, #1
    str x3, [x19, #0x58]            // record MP violation
4:  stlr_off x20, x19, 0x50         // mp_ack = iter
    add x20, x20, #1
    cmp x20, #SMP_ITERS
    b.le mp_r_loop

    // Phase 3: SB peer
5:  ldar_off x0, x19, 0x08
    cmp x0, #3
    b.lo 5b
    mov x20, #1
sb_1_loop:
6:  ldar_off x1, x19, 0xa0          // wait sb_go == iter
    cmp x1, x20
    b.ne 6b
    mov x1, #1
    str x1, [x19, #0x88]            // y = 1
    dmb ish
    ldr x2, [x19, #0x80]            // r1 = x
    str x2, [x19, #0x98]
    stlr_off x20, x19, 0xa8         // sb_done1 = iter
    add x20, x20, #1
    cmp x20, #SMP_ITERS
    b.le sb_1_loop

    // Phase 4: Cross-vCPU TLBI shootdown reader
7:  ldar_off x0, x19, 0x08
    cmp x0, #4
    b.lo 7b
    ldr x1, =VA_USER
    warm_load                       // cache VA_USER -> PA_USER_A in vCPU 1's TLB
    mov x0, #1
    stlr_off x0, x19, 0xb0          // notify vCPU 0
8:  ldar_off x0, x19, 0xb0          // wait for vCPU 0 to remap + TLBI VMALLE1IS
    cmp x0, #2
    b.ne 8b
    warm_load                       // MUST see new PA_USER_B value!
    str x2, [x19, #0xb8]
    mov x0, #3
    stlr_off x0, x19, 0xb0

sec_wait_exit:
9:  ldar_off x0, x19, 0x08
    cmp x0, #5
    b.lo 9b
    movz x0, #0x8400, lsl #16
    movk x0, #2                     // PSCI_CPU_OFF
    hvc #0
    b .

// Shared atomic stress routine (x19 = SMP_AREA)
do_contended_atomics:
    add x10, x19, #0x18             // llsc_cnt
    add x11, x19, #0x20             // ldadd_cnt
    add x12, x19, #0x28             // cas_cnt
    mov x13, #SMP_ITERS
1:  ldaxr x0, [x10]
    add x0, x0, #1
    stlxr w1, x0, [x10]
    cbnz w1, 1b
    mov x2, #1
    ldaddal x2, xzr, [x11]
2:  ldr x0, [x12]
    add x1, x0, #1
    mov x3, x0
    casal x0, x1, [x12]
    cmp x0, x3
    b.ne 2b
    subs x13, x13, #1
    b.ne 1b
    mov x2, #1
    add x14, x19, #0x10
    ldaddal x2, xzr, [x14]          // done_cnt++
    ret

// ===========================================================================
// PL011 print_str (x0 = nul-terminated string)
// ===========================================================================
print_str:
    ldr x1, =UART
1:  ldrb w2, [x0], #1
    cbz w2, 2f
    strb w2, [x1]
    b 1b
2:  ret

// ===========================================================================
// Exception vectors (EL1t, EL1h, EL0-64, EL0-32)
// ===========================================================================
    .balign 2048
vectors:
    // EL1t
    b sync_el1
    .balign 128
    b irq_el1
    .balign 128
    b .
    .balign 128
    b .
    .balign 128
    // EL1h
    b sync_el1
    .balign 128
    b irq_el1
    .balign 128
    b .
    .balign 128
    b .
    .balign 128
    // EL0 AArch64
    b sync_el0
    .balign 128
    b irq_el1
    .balign 128
    b .
    .balign 128
    b .
    .balign 128
    // EL0 AArch32
    b .
    .balign 128
    b .
    .balign 128
    b .
    .balign 128
    b .

sync_el1:
    stp x0, x1, [sp, #-32]!
    stp x2, x3, [sp, #16]
    mrs x0, esr_el1
    mrs x1, far_el1
    adr x2, last_exc
    stp x0, x1, [x2]
    // Record (handler_pan != 0) | ((spsr_pan != 0) << 1)
    mrs x3, pan
    lsr x3, x3, #22
    and x3, x3, #1
    mrs x1, spsr_el1
    lsr x1, x1, #22
    and x1, x1, #1
    orr x3, x3, x1, lsl #1
    str x3, [x2, #16]
    // Advance ELR past faulting instruction unless SVC (EC == 0x15)
    lsr x0, x0, #26
    cmp x0, #0x15
    b.eq 1f
    mrs x1, elr_el1
    add x1, x1, #4
    msr elr_el1, x1
1:  ldp x2, x3, [sp, #16]
    ldp x0, x1, [sp], #32
    eret

sync_el0:
    // Record ESR and return directly into EL1h at `el0_return_pc`
    mrs x0, esr_el1
    adr x1, last_exc
    str x0, [x1]
    adr x1, el0_return_pc
    ldr x0, [x1]
    msr elr_el1, x0
    mov x0, #0x3c5                  // EL1h, DAIF masked
    msr spsr_el1, x0
    eret

irq_el1:
    stp x0, x1, [sp, #-16]!
    ldr x0, =GICC
    ldr w1, [x0, #0x00c]            // GICC_IAR
    and w1, w1, #0x3ff
    adr x0, irq_seen
    str x1, [x0]
    msr cntv_ctl_el0, xzr           // silence virtual timer
    isb
    ldr x0, =GICC
    str w1, [x0, #0x010]            // GICC_EOIR
    ldp x0, x1, [sp], #16
    eret

// ===========================================================================
// Constants, test vectors, and state
// ===========================================================================
    .ltorg
    .balign 16
last_exc:
    .quad 0, 0, 0
el0_return_pc:
    .quad 0
irq_seen:
    .quad 0

    .balign 16
aes_pt:
    .byte 0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d
    .byte 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34
aes_ct:
    .byte 0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb
    .byte 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32
// FIPS-197 AES-128 expanded round keys RK0..RK10
aes_rkeys:
    .byte 0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c
    .byte 0xa0, 0xfa, 0xfe, 0x17, 0x88, 0x54, 0x2c, 0xb1, 0x23, 0xa3, 0x39, 0x39, 0x2a, 0x6c, 0x76, 0x05
    .byte 0xf2, 0xc2, 0x95, 0xf2, 0x7a, 0x96, 0xb9, 0x43, 0x59, 0x35, 0x80, 0x7a, 0x73, 0x59, 0xf6, 0x7f
    .byte 0x3d, 0x80, 0x47, 0x7d, 0x47, 0x16, 0xfe, 0x3e, 0x1e, 0x23, 0x7e, 0x44, 0x6d, 0x7a, 0x88, 0x3b
    .byte 0xef, 0x44, 0xa5, 0x41, 0xa8, 0x52, 0x5b, 0x7f, 0xb6, 0x71, 0x25, 0x3b, 0xdb, 0x0b, 0xad, 0x00
    .byte 0xd4, 0xd1, 0xc6, 0xf8, 0x7c, 0x83, 0x9d, 0x87, 0xca, 0xf2, 0xb8, 0xbc, 0x11, 0xf9, 0x15, 0xbc
    .byte 0x6d, 0x88, 0xa3, 0x7a, 0x11, 0x0b, 0x3e, 0xfd, 0xdb, 0xf9, 0x86, 0x41, 0xca, 0x00, 0x93, 0xfd
    .byte 0x4e, 0x54, 0xf7, 0x0e, 0x5f, 0x5f, 0xc9, 0xf3, 0x84, 0xa6, 0x4f, 0xb2, 0x4e, 0xa6, 0xdc, 0x4f
    .byte 0xea, 0xd2, 0x73, 0x21, 0xb5, 0x8d, 0xba, 0xd2, 0x31, 0x2b, 0xf5, 0x60, 0x7f, 0x8d, 0x29, 0x2f
    .byte 0xac, 0x77, 0x66, 0xf3, 0x19, 0xfa, 0xdc, 0x21, 0x28, 0xd1, 0x29, 0x41, 0x57, 0x5c, 0x00, 0x6e
    .byte 0xd0, 0x14, 0xf9, 0xa8, 0xc9, 0xee, 0x25, 0x89, 0xe1, 0x3f, 0x0c, 0xc8, 0xb6, 0x63, 0x0c, 0xa6

    .balign 16
sha256_iv:
    .word 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
    .word 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
sha256_msg:
    .word 0x61626380, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24
sha256_expect:
    .word 0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223
    .word 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad
sha256_k:
    .word 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5
    .word 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    .word 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3
    .word 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    .word 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc
    .word 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    .word 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7
    .word 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    .word 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13
    .word 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    .word 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3
    .word 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    .word 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5
    .word 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    .word 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208
    .word 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2

msg_pass_mmu:    .asciz "PASS mmu_pan_tlbi\n"
msg_pass_el0:    .asciz "PASS el0_irq_timer\n"
msg_pass_crypto: .asciz "PASS crypto_vecs\n"
msg_pass_smp:    .asciz "PASS smp_litmus\n"
msg_all_done:    .asciz "ALL PASS\n"

msg_f_pan0: .asciz "FAIL pan_read0\n"
msg_f_pan1: .asciz "FAIL pan_fault\n"
msg_f_ldtr: .asciz "FAIL pan_ldtr\n"
msg_f_kern: .asciz "FAIL pan_kern\n"
msg_f_at:   .asciz "FAIL pan_at\n"
msg_f_dc:   .asciz "FAIL pan_dc\n"
msg_f_sru:  .asciz "FAIL sysreg_ud\n"
msg_f_eret: .asciz "FAIL pan_eret\n"
msg_f_span: .asciz "FAIL pan_span\n"
msg_f_asid: .asciz "FAIL asid\n"
msg_f_tlbi: .asciz "FAIL tlbi\n"
msg_f_ro:   .asciz "FAIL ro_abort\n"
msg_f_el0:  .asciz "FAIL el0_svc\n"
msg_f_dczid:.asciz "FAIL el0_dczid\n"
msg_f_tmr:  .asciz "FAIL timer_irq\n"
msg_f_aes:  .asciz "FAIL crypto_aes\n"
msg_f_pmu:  .asciz "FAIL crypto_pmull\n"
msg_f_sha:  .asciz "FAIL crypto_sha256\n"
msg_f_psci: .asciz "FAIL smp_psci\n"
msg_f_llsc: .asciz "FAIL smp_llsc\n"
msg_f_lse:  .asciz "FAIL smp_lse\n"
msg_f_cas:  .asciz "FAIL smp_cas\n"
msg_f_mp:   .asciz "FAIL smp_mp\n"
msg_f_sb:   .asciz "FAIL smp_sb\n"
msg_f_tis:  .asciz "FAIL smp_tlbi_is\n"
msg_f_smc:  .asciz "FAIL smp_smc\n"
