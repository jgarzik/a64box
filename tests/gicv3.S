// SPDX-License-Identifier: GPL-3.0-only
// Drives a GICv3 with 18 vCPUs and prints every value it observes.
// tools/check-gicv3 compares the output of QEMU and a64box.
.arch armv8.2-a

.equ GICD, 0x08000000
.equ GICR, 0x080a0000
.equ GICR_SGI, 0x10000
.equ UART, 0x09000000
.equ PEER, 0x101                        // CPU 17 is the second of cluster 1
.equ PEER_REDIST, GICR + 17 * 0x20000

.text
    b start
    .long 0
    .quad 0x80000, 0x200000, 2
    .quad 0, 0, 0
    .ascii "ARM\x64"
    .long 0

// Prints label \name and the value of x0.
.macro show name
    adr x1, 9f
    bl print
    b 8f
9:  .asciz "\name"
    .balign 4
8:
.endm

.macro show_reg name, reg
    mrs x0, \reg
    show "\name"
.endm

.macro show_word name, base, offset
    ldr w0, [\base, #\offset]
    show "\name"
.endm

// Acknowledges an interrupt and prints its ID.
.macro acknowledge
    mrs x0, ICC_IAR1_EL1
    dsb sy
    show "iar1"
.endm

.macro send value
    ldr x0, =\value
    msr ICC_SGI1R_EL1, x0
    isb
    dsb sy
.endm

start:
    adr x0, stack_top
    mov sp, x0
    ldr x19, =GICD
    ldr x20, =GICR
    ldr x21, =GICR + GICR_SGI
    ldr x22, =UART
    adr x23, mailbox

    mrs x0, ID_AA64PFR0_EL1
    ubfx x0, x0, #24, #4
    show "pfr0.gic"
    mrs x0, MPIDR_EL1
    show "mpidr"

    // Identification and reset values.
    ldr x1, =GICD + 0xffe8
    ldr w0, [x1]
    and w0, w0, #0xf0
    show "gicd_pidr2.arch"
    ldr w0, [x20, #0x8]
    ldr w2, =0xffff10
    and w0, w0, w2
    show "gicr0_typer"
    ldr x1, =PEER_REDIST
    ldr x0, [x1, #8]
    ldr x2, =0xffffffff00ffff10
    and x0, x0, x2
    show "gicr17_typer"
    show_word "gicr0_waker", x20, 0x14

    // The CPU interface accepts and clamps its controls.
    show_reg "sre", ICC_SRE_EL1
    mrs x0, ICC_CTLR_EL1
    mov x2, #0x703
    and x0, x0, x2
    show "ctlr"
    mov x0, #0xff
    msr ICC_PMR_EL1, x0
    show_reg "pmr", ICC_PMR_EL1
    msr ICC_BPR0_EL1, xzr
    msr ICC_BPR1_EL1, xzr
    show_reg "bpr0", ICC_BPR0_EL1
    show_reg "bpr1", ICC_BPR1_EL1
    show_reg "rpr idle", ICC_RPR_EL1

    // Group 1 everywhere, SGI 1 at 0xa0 and SGI 2 at 0x40.
    mov x0, x20
    bl setup_redistributor
    mov w0, #0x12
    str w0, [x19]
    dsb sy
    ldr w0, [x19]
    mov w2, #0x53
    and w0, w0, w2
    show "gicd_ctlr"
    show_word "igroupr0", x21, 0x80
    show_word "isenabler0", x21, 0x100
    show_word "ipriorityr0", x21, 0x400
    mov x0, #1
    msr ICC_IGRPEN1_EL1, x0
    isb
    show_reg "igrpen1", ICC_IGRPEN1_EL1
    acknowledge

    // One interrupt, then a more urgent one that preempts it.
    send 0x01000001
    show_reg "isr", ISR_EL1
    show_reg "hppir1", ICC_HPPIR1_EL1
    show_word "ispendr0", x21, 0x200
    acknowledge
    show_word "ispendr0", x21, 0x200
    show_word "isactiver0", x21, 0x300
    show_reg "rpr", ICC_RPR_EL1
    show_reg "ap1r0", ICC_AP1R0_EL1
    send 0x01000001
    show_reg "isr same", ISR_EL1
    send 0x02000001
    show_reg "isr urgent", ISR_EL1
    acknowledge
    show_reg "rpr", ICC_RPR_EL1
    show_reg "ap1r0", ICC_AP1R0_EL1
    mov x0, #2
    msr ICC_EOIR1_EL1, x0
    isb
    show_reg "rpr", ICC_RPR_EL1
    show_word "isactiver0", x21, 0x300
    mov x0, #1
    msr ICC_EOIR1_EL1, x0
    isb
    show_reg "rpr", ICC_RPR_EL1
    // The copy of SGI 1 sent while it was active is still pending.
    acknowledge
    mov x0, #1
    msr ICC_EOIR1_EL1, x0
    isb
    acknowledge

    // EOImode splits the priority drop from deactivation.
    mov x0, #2
    msr ICC_CTLR_EL1, x0
    isb
    send 0x01000001
    acknowledge
    mov x0, #1
    msr ICC_EOIR1_EL1, x0
    isb
    show_reg "split rpr", ICC_RPR_EL1
    show_word "split isactiver0", x21, 0x300
    mov x0, #1
    msr ICC_DIR_EL1, x0
    isb
    dsb sy
    show_word "split isactiver0", x21, 0x300
    msr ICC_CTLR_EL1, xzr

    // The priority mask hides SGI 1 from the CPU.
    mov x0, #0xa0
    msr ICC_PMR_EL1, x0
    isb
    send 0x01000001
    show_reg "masked isr", ISR_EL1
    show_reg "masked hppir1", ICC_HPPIR1_EL1
    acknowledge
    mov x0, #0xff
    msr ICC_PMR_EL1, x0
    isb
    show_reg "unmasked isr", ISR_EL1
    acknowledge
    mov x0, #1
    msr ICC_EOIR1_EL1, x0

    // Binary point 7 groups priorities by bit 7 only.
    mov x0, #7
    msr ICC_BPR1_EL1, x0
    isb
    show_reg "bpr1", ICC_BPR1_EL1
    send 0x01000001
    acknowledge
    show_reg "grouped rpr", ICC_RPR_EL1
    mov x0, #1
    msr ICC_EOIR1_EL1, x0
    msr ICC_BPR1_EL1, xzr
    isb

    // Wake the peer and reach it by affinity, by broadcast and by SPI route.
    ldr x0, =PEER_REDIST
    bl setup_redistributor
    ldr x0, =0xc4000003
    mov x1, #PEER
    adr x2, peer
    mov x3, #0
    hvc #0
    show "cpu_on"
    ldr x0, =0xc4000003
    mov x1, #17
    adr x2, peer
    hvc #0
    show "cpu_on bad affinity"
    bl wait_peer
    ldr x0, =0xc4000004
    mov x1, #PEER
    mov x2, #0
    hvc #0
    show "affinity_info"
    send 0x03010002                     // SGI 3 to 0.0.1.1
    bl wait_peer
    show "peer sgi"
    send 0x0000010004000000             // SGI 4 to all others
    bl wait_peer
    show "peer broadcast"
    show_reg "self after broadcast", ICC_HPPIR1_EL1

    mov w0, #1 << 8                     // SPI 8 is interrupt 40
    str w0, [x19, #0x84]
    mov x0, #PEER
    add x1, x19, #0x6000
    str x0, [x1, #8 * 40]
    ldr x0, [x1, #8 * 40]
    show "irouter40"
    mov w0, #1 << 8
    str w0, [x19, #0x104]
    str w0, [x19, #0x204]
    bl wait_peer
    show "peer spi"
    show_word "isactiver1", x19, 0x304

    ldr w0, =0x84000008
    hvc #0
    b .

// Puts every private interrupt of the redistributor at x0 in group 1.
setup_redistributor:
    str wzr, [x0, #0x14]
1:  ldr w1, [x0, #0x14]
    tbnz w1, #2, 1b
    add x0, x0, #GICR_SGI
    mov w1, #-1
    str w1, [x0, #0x80]
    mov w1, #0xffff
    str w1, [x0, #0x100]
    ldr w1, =0x8040a500
    str w1, [x0, #0x400]
    dsb sy
    ret

// The peer reports each interrupt it acknowledges through the mailbox.
peer:
    adr x23, mailbox
    mov x0, #0xff
    msr ICC_PMR_EL1, x0
    mov x0, #1
    msr ICC_IGRPEN1_EL1, x0
    isb
    mov x0, #0x800
    b 2f
1:  mrs x0, ICC_IAR1_EL1
    dsb sy
    cmp x0, #1020
    b.hs 1b
    msr ICC_EOIR1_EL1, x0
    isb
2:  orr x0, x0, #1 << 32
    stlr x0, [x23]
3:  ldar x1, [x23]
    cbnz x1, 3b
    b 1b

// Waits for a report, clears the mailbox and returns the interrupt in x0.
wait_peer:
    ldar x0, [x23]
    cbz x0, wait_peer
    stlr xzr, [x23]
    mov w0, w0
    ret

// Prints the string at x1, a space and x0 in hexadecimal.
print:
    ldrb w2, [x1], #1
    cbz w2, 1f
    str w2, [x22]
    b print
1:  mov w2, #' '
    str w2, [x22]
    mov x3, #64
2:  sub x3, x3, #4
    lsr x2, x0, x3
    and x2, x2, #15
    cmp x2, #10
    add x4, x2, #'0'
    add x5, x2, #'a' - 10
    csel x2, x4, x5, lo
    str w2, [x22]
    cbnz x3, 2b
    mov w2, #'\n'
    str w2, [x22]
    ret

    .ltorg
.balign 16
mailbox:
    .quad 0, 0
    .space 4096
stack_top:
