//! Device tree for the virt board.

use crate::board::{
    FLASH_BASE, FLASH_SIZE, GIC_BASE, MAX_VIRTIO, RAM_BASE, ROM_BASE, ROM_SIZE, RTC_BASE, RTC_SIZE,
    RTC_SPI, Topology, UART_BASE, UART_SIZE, UART_SPI, V2M_BASE, VIRTIO_BASE, VIRTIO_SIZE,
    VIRTIO_SPI,
};
use crate::dev::gic::{Version, affinity, v2m};
use crate::dev::pci;
use vm_fdt::{Error, FdtWriter};

/// Node handles.
const GIC: u32 = 1;
const CLOCK: u32 = 2;
const V2M: u32 = 3;

pub fn build(
    ram: u64,
    initrd: Option<std::ops::Range<u64>>,
    args: &str,
    seed: &[u8; 40],
    machine: &Topology,
) -> Result<Vec<u8>, Error> {
    let vcpus = machine.vcpus;
    assert!(
        machine.virtio <= MAX_VIRTIO,
        "virtio_count exceeds MAX_VIRTIO ({MAX_VIRTIO})"
    );
    let mut fdt = FdtWriter::new()?;
    let root = fdt.begin_node("")?;
    fdt.property_string("compatible", "linux,dummy-virt")?;
    fdt.property_string("model", "linux,dummy-virt")?;
    fdt.property_u32("#address-cells", 2)?;
    fdt.property_u32("#size-cells", 2)?;
    fdt.property_u32("interrupt-parent", GIC)?;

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
        let address = affinity(cpu);
        let name = format!("cpu@{address:x}");
        let node = fdt.begin_node(&name)?;
        fdt.property_string("device_type", "cpu")?;
        fdt.property_string("compatible", "arm,armv8")?;
        fdt.property_u32("reg", address as u32)?;
        fdt.property_string("enable-method", "psci")?;
        fdt.end_node(node)?;
    }
    fdt.end_node(cpus)?;

    let node = fdt.begin_node("psci")?;
    fdt.property_string("compatible", "arm,psci-0.2")?;
    fdt.property_string("method", "hvc")?;
    fdt.end_node(node)?;

    interrupt_controller(&mut fdt, machine)?;

    let node = fdt.begin_node("timer")?;
    fdt.property_string("compatible", "arm,armv8-timer")?;
    fdt.property_null("always-on")?;
    // GICv2 names the target CPUs of a private interrupt. GICv3 does not.
    let targets = match machine.gic {
        Version::V2 => (1 << vcpus) - 1,
        Version::V3 => 0,
    };
    let ppi_flags = targets << 8 | 4;
    fdt.property_array_u32(
        "interrupts",
        &[
            1, 13, ppi_flags, 1, 14, ppi_flags, 1, 11, ppi_flags, 1, 10, ppi_flags,
        ],
    )?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("apb-pclk")?;
    fdt.property_phandle(CLOCK)?;
    fdt.property_string("compatible", "fixed-clock")?;
    fdt.property_u32("#clock-cells", 0)?;
    fdt.property_u32("clock-frequency", 24_000_000)?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("pl011@9000000")?;
    fdt.property("compatible", b"arm,pl011\0arm,primecell\0")?;
    fdt.property_array_u64("reg", &[UART_BASE, UART_SIZE])?;
    fdt.property_array_u32("interrupts", &[0, UART_SPI as u32, 4])?;
    fdt.property_array_u32("clocks", &[CLOCK, CLOCK])?;
    fdt.property("clock-names", b"uartclk\0apb_pclk\0")?;
    fdt.end_node(node)?;

    let node = fdt.begin_node("pl031@9010000")?;
    fdt.property("compatible", b"arm,pl031\0arm,primecell\0")?;
    fdt.property_array_u64("reg", &[RTC_BASE, RTC_SIZE])?;
    fdt.property_array_u32("interrupts", &[0, RTC_SPI as u32, 4])?;
    fdt.property_u32("clocks", CLOCK)?;
    fdt.property_string("clock-names", "apb_pclk")?;
    fdt.end_node(node)?;

    for slot in 0..machine.virtio {
        let addr = VIRTIO_BASE + (slot as u64) * VIRTIO_SIZE;
        let name = format!("virtio_mmio@{addr:x}");
        let node = fdt.begin_node(&name)?;
        fdt.property_string("compatible", "virtio,mmio")?;
        fdt.property_array_u64("reg", &[addr, VIRTIO_SIZE])?;
        fdt.property_array_u32("interrupts", &[0, (VIRTIO_SPI + slot) as u32, 4])?;
        fdt.property_null("dma-coherent")?;
        fdt.end_node(node)?;
    }
    pci_host(&mut fdt)?;
    if machine.firmware {
        flash_banks(&mut fdt)?;
    }
    fdt.end_node(root)?;
    fdt.finish()
}

fn interrupt_controller(fdt: &mut FdtWriter, machine: &Topology) -> Result<(), Error> {
    let compatible = match machine.gic {
        Version::V2 => "arm,cortex-a15-gic",
        Version::V3 => "arm,gic-v3",
    };
    let [(_, distributor), (offset, size)] = machine.gic.regions(machine.vcpus);

    let node = fdt.begin_node("intc@8000000")?;
    fdt.property_phandle(GIC)?;
    fdt.property_string("compatible", compatible)?;
    fdt.property_array_u64("reg", &[GIC_BASE, distributor, GIC_BASE + offset, size])?;
    fdt.property_null("interrupt-controller")?;
    fdt.property_u32("#interrupt-cells", 3)?;
    fdt.property_u32("#address-cells", 2)?;
    fdt.property_u32("#size-cells", 2)?;
    fdt.property_null("ranges")?;

    let frame = fdt.begin_node("v2m@8020000")?;
    fdt.property_phandle(V2M)?;
    fdt.property_string("compatible", "arm,gic-v2m-frame")?;
    fdt.property_null("msi-controller")?;
    fdt.property_array_u64("reg", &[V2M_BASE, v2m::SIZE])?;
    fdt.end_node(frame)?;
    fdt.end_node(node)
}

fn flash_banks(fdt: &mut FdtWriter) -> Result<(), Error> {
    for (compatible, base, size) in [
        ("mtd-rom", ROM_BASE, ROM_SIZE),
        ("cfi-flash", FLASH_BASE, FLASH_SIZE),
    ] {
        let node = fdt.begin_node(&format!("flash@{base:x}"))?;
        fdt.property_string("compatible", compatible)?;
        fdt.property_array_u64("reg", &[base, size])?;
        fdt.property_u32("bank-width", 4)?;
        fdt.end_node(node)?;
    }
    Ok(())
}

fn pci_host(fdt: &mut FdtWriter) -> Result<(), Error> {
    let cells = |value: u64| [(value >> 32) as u32, value as u32];
    // Each range is a PCI address, a CPU address and a size.
    const PORTS: u32 = 0x0100_0000;
    const MEMORY: u32 = 0x0200_0000;
    let mut ranges = Vec::new();
    for (space, bus, cpu, size) in [
        (PORTS, 0, pci::PORT_BASE, pci::PORT_SIZE),
        (MEMORY, pci::MEMORY_BASE, pci::MEMORY_BASE, pci::MEMORY_SIZE),
    ] {
        ranges.push(space);
        ranges.extend([bus, cpu, size].into_iter().flat_map(cells));
    }

    // The map covers four slots, because the rotation repeats after that.
    let mut map = Vec::new();
    for slot in 0..pci::INTX_PINS {
        for pin in 0..pci::INTX_PINS {
            let spi = pci::INTX_SPI + (slot + pin) % pci::INTX_PINS;
            map.extend([(slot as u32) << 11, 0, 0, pin as u32 + 1]);
            map.extend([GIC, 0, 0, 0, spi as u32, 4]);
        }
    }

    let node = fdt.begin_node("pcie@10000000")?;
    fdt.property_string("compatible", "pci-host-ecam-generic")?;
    fdt.property_string("device_type", "pci")?;
    fdt.property_u32("#address-cells", 3)?;
    fdt.property_u32("#size-cells", 2)?;
    fdt.property_u32("#interrupt-cells", 1)?;
    fdt.property_array_u64("reg", &[pci::ECAM_BASE, pci::ECAM_SIZE])?;
    fdt.property_array_u32("bus-range", &[0, pci::BUSES - 1])?;
    fdt.property_u32("linux,pci-domain", 0)?;
    fdt.property_null("dma-coherent")?;
    fdt.property_array_u32("ranges", &ranges)?;
    fdt.property_array_u32("interrupt-map-mask", &[3 << 11, 0, 0, 7])?;
    fdt.property_array_u32("interrupt-map", &map)?;
    fdt.property_array_u32("msi-map", &[0, V2M, 0, 0x1_0000])?;
    fdt.end_node(node)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(gic: Version, vcpus: usize, virtio: usize) -> Topology {
        Topology {
            vcpus,
            gic,
            virtio,
            firmware: false,
        }
    }

    fn contains(tree: &[u8], text: &[u8]) -> bool {
        tree.windows(text.len()).any(|window| window == text)
    }

    #[test]
    fn describes_the_configured_machine() {
        let seed = [7; 40];
        let initrd = Some(0x4800_0000..0x4900_0000);
        let tree = build(1 << 30, initrd, "quiet", &seed, &machine(Version::V2, 4, 0)).unwrap();
        assert_eq!(tree[..4], [0xd0, 0x0d, 0xfe, 0xed]);
        let expected: [&[u8]; 10] = [
            b"model\0",
            b"arm,pl011",
            b"arm,pl031",
            b"arm,psci-0.2",
            b"cpu@3",
            b"enable-method",
            b"quiet",
            b"linux,initrd-end",
            b"arm,gic-v2m-frame",
            b"pci-host-ecam-generic",
        ];
        assert!(expected.iter().all(|text| contains(&tree, text)));
        assert!(!contains(&tree, b"virtio,mmio"));
        // Without an initramfs the properties are absent; multiple VirtIO slots emit distinct nodes.
        let tree = build(1 << 30, None, "", &seed, &machine(Version::V2, 1, 2)).unwrap();
        assert!(!contains(&tree, b"linux,initrd-end"));
        assert!(!contains(&tree, b"cpu@1"));
        assert!(contains(&tree, b"virtio_mmio@a000000"));
        assert!(contains(&tree, b"virtio_mmio@a000200"));
        assert!(contains(&tree, b"arm,cortex-a15-gic"));
        // Sixteen CPUs fill a cluster, so CPU 16 is at affinity 1.0.
        let tree = build(1 << 30, None, "", &seed, &machine(Version::V3, 17, 0)).unwrap();
        assert!(contains(&tree, b"arm,gic-v3"));
        assert!(contains(&tree, b"cpu@f\0") && contains(&tree, b"cpu@100\0"));
        assert!(!contains(&tree, b"cpu@10\0"));
        // Flash banks come with firmware.
        assert!(!contains(&tree, b"cfi-flash"));
        let mut with_firmware = machine(Version::V2, 1, 0);
        with_firmware.firmware = true;
        let tree = build(1 << 30, None, "", &seed, &with_firmware).unwrap();
        assert!(contains(&tree, b"flash@0\0") && contains(&tree, b"flash@4000000\0"));
    }
}
