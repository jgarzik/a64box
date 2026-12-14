//! Device tree for the virt board (1..=8 vCPUs, GICv2).
use crate::board::{
    GIC_BASE, MAX_VIRTIO, RAM_BASE, RTC_BASE, RTC_SIZE, RTC_SPI, UART_BASE, UART_SIZE, UART_SPI,
    VIRTIO_BASE, VIRTIO_SIZE, VIRTIO_SPI,
};
use vm_fdt::{Error, FdtWriter};

pub fn build(
    ram: u64,
    initrd: Option<std::ops::Range<u64>>,
    args: &str,
    seed: &[u8; 40],
    virtio_count: usize,
    vcpus: usize,
) -> Result<Vec<u8>, Error> {
    assert!((1..=8).contains(&vcpus), "GICv2 supports 1..=8 vCPUs");
    assert!(
        virtio_count <= MAX_VIRTIO,
        "virtio_count exceeds MAX_VIRTIO ({MAX_VIRTIO})"
    );
    let mut fdt = FdtWriter::new()?;
    let root = fdt.begin_node("")?;
    fdt.property_string("compatible", "linux,dummy-virt")?;
    fdt.property_string("model", "linux,dummy-virt")?;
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
    for cpu in 0..vcpus {
        let name = format!("cpu@{cpu}");
        let node = fdt.begin_node(&name)?;
        fdt.property_string("device_type", "cpu")?;
        fdt.property_string("compatible", "arm,armv8")?;
        fdt.property_u32("reg", cpu as u32)?;
        fdt.property_string("enable-method", "psci")?;
        fdt.end_node(node)?;
    }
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
    let ppi_flags = (((1u32 << vcpus) - 1) << 8) | 4;
    fdt.property_array_u32(
        "interrupts",
        &[
            1, 13, ppi_flags, 1, 14, ppi_flags, 1, 11, ppi_flags, 1, 10, ppi_flags,
        ],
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

    let node = fdt.begin_node("pl031@9010000")?;
    fdt.property("compatible", b"arm,pl031\0arm,primecell\0")?;
    fdt.property_array_u64("reg", &[RTC_BASE, RTC_SIZE])?;
    fdt.property_array_u32("interrupts", &[0, RTC_SPI as u32, 4])?;
    fdt.property_u32("clocks", 2)?;
    fdt.property_string("clock-names", "apb_pclk")?;
    fdt.end_node(node)?;

    for slot in 0..virtio_count {
        let addr = VIRTIO_BASE + (slot as u64) * VIRTIO_SIZE;
        let name = format!("virtio_mmio@{addr:x}");
        let node = fdt.begin_node(&name)?;
        fdt.property_string("compatible", "virtio,mmio")?;
        fdt.property_array_u64("reg", &[addr, VIRTIO_SIZE])?;
        fdt.property_array_u32("interrupts", &[0, (VIRTIO_SPI + slot) as u32, 4])?;
        fdt.property_null("dma-coherent")?;
        fdt.end_node(node)?;
    }
    fdt.end_node(root)?;
    fdt.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains(tree: &[u8], text: &[u8]) -> bool {
        tree.windows(text.len()).any(|window| window == text)
    }

    #[test]
    fn describes_the_configured_machine() {
        let seed = [7; 40];
        let initrd = Some(0x4800_0000..0x4900_0000);
        let tree = build(1 << 30, initrd, "quiet", &seed, 0, 4).unwrap();
        assert_eq!(tree[..4], [0xd0, 0x0d, 0xfe, 0xed]);
        let expected: [&[u8]; 8] = [
            b"model\0",
            b"arm,pl011",
            b"arm,pl031",
            b"arm,psci-0.2",
            b"cpu@3",
            b"enable-method",
            b"quiet",
            b"linux,initrd-end",
        ];
        assert!(expected.iter().all(|text| contains(&tree, text)));
        assert!(!contains(&tree, b"virtio,mmio"));
        // Without an initramfs the properties are absent; multiple VirtIO slots emit distinct nodes.
        let tree = build(1 << 30, None, "", &seed, 2, 1).unwrap();
        assert!(!contains(&tree, b"linux,initrd-end"));
        assert!(!contains(&tree, b"cpu@1"));
        assert!(contains(&tree, b"virtio_mmio@a000000"));
        assert!(contains(&tree, b"virtio_mmio@a000200"));
    }
}
