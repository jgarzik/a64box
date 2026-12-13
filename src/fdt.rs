//! Device tree for the single-core virt board.
use crate::board::{GIC_BASE, RAM_BASE, UART_BASE, UART_SIZE, UART_SPI};
use vm_fdt::{Error, FdtWriter};

pub fn build(
    ram: u64,
    initrd: Option<std::ops::Range<u64>>,
    args: &str,
    seed: &[u8; 40],
) -> Result<Vec<u8>, Error> {
    let mut fdt = FdtWriter::new()?;
    let root = fdt.begin_node("")?;
    fdt.property_string("compatible", "linux,dummy-virt")?;
    fdt.property_u32("#address-cells", 2)?;
    fdt.property_u32("#size-cells", 2)?;
    fdt.property_u32("interrupt-parent", 1)?;

    let node = fdt.begin_node("chosen")?;
    fdt.property_string("bootargs", args)?;
    fdt.property("rng-seed", &seed[..32])?;
    fdt.property("kaslr-seed", &seed[32..])?;
    fdt.property_string("stdout-path", "/pl011@9000000")?;
    if let Some(initrd) = initrd {
        fdt.property_u64("linux,initrd-start", initrd.start)?;
        fdt.property_u64("linux,initrd-end", initrd.end)?;
    }
    fdt.end_node(node)?;

    let node = fdt.begin_node("memory@40000000")?;
    fdt.property_string("device_type", "memory")?;
    fdt.property_array_u64("reg", &[RAM_BASE, ram])?;
    fdt.end_node(node)?;

    let cpus = fdt.begin_node("cpus")?;
    fdt.property_u32("#address-cells", 1)?;
    fdt.property_u32("#size-cells", 0)?;
    let node = fdt.begin_node("cpu@0")?;
    fdt.property_string("device_type", "cpu")?;
    fdt.property_string("compatible", "arm,armv8")?;
    fdt.property_u32("reg", 0)?;
    fdt.end_node(node)?;
    fdt.end_node(cpus)?;

    let node = fdt.begin_node("psci")?;
    fdt.property_string("compatible", "arm,psci-0.2")?;
    fdt.property_string("method", "hvc")?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("intc@8000000")?;
    fdt.property_phandle(1)?;
    fdt.property_string("compatible", "arm,cortex-a15-gic")?;
    fdt.property_array_u64("reg", &[GIC_BASE, 0x10000, GIC_BASE + 0x10000, 0x10000])?;
    fdt.property_null("interrupt-controller")?;
    fdt.property_u32("#interrupt-cells", 3)?;
    fdt.property_u32("#address-cells", 0)?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("timer")?;
    fdt.property_string("compatible", "arm,armv8-timer")?;
    fdt.property_null("always-on")?;
    fdt.property_array_u32(
        "interrupts",
        &[1, 13, 0x104, 1, 14, 0x104, 1, 11, 0x104, 1, 10, 0x104],
    )?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("apb-pclk")?;
    fdt.property_phandle(2)?;
    fdt.property_string("compatible", "fixed-clock")?;
    fdt.property_u32("#clock-cells", 0)?;
    fdt.property_u32("clock-frequency", 24_000_000)?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("pl011@9000000")?;
    fdt.property("compatible", b"arm,pl011\0arm,primecell\0")?;
    fdt.property_array_u64("reg", &[UART_BASE, UART_SIZE])?;
    fdt.property_array_u32("interrupts", &[0, UART_SPI as u32, 4])?;
    fdt.property_array_u32("clocks", &[2, 2])?;
    fdt.property("clock-names", b"uartclk\0apb_pclk\0")?;
    fdt.end_node(node)?;
    fdt.end_node(root)?;
    fdt.finish()
}
