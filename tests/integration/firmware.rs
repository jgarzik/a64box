//! Boot from firmware in ROM, with variables in the flash bank.

use super::common::{Asm, TempDir, armemu_env};
use std::time::Duration;

const FLASH: u64 = 0x0400_0000;
const FLASH_SIZE: u64 = 64 << 20;
const RAM: u64 = 0x4000_0000;
const MARKER: u32 = 0x5245_4254;

/// Firmware that checks its ROM, then programs a flash word and resets.
/// The second boot finds the word and powers off.
fn firmware() -> Vec<u8> {
    let mut a = Asm::new();
    a.print_str(b"rom ");

    // The device tree's magic number is at the start of RAM.
    a.mov_imm64(8, RAM);
    a.ldr_w(1, 8, 0);
    a.print_hex64(1);

    // ROM keeps its first word however often the guest writes to it.
    a.mov_imm64(8, 0);
    a.mov_imm64(6, 0xdead_beef);
    a.mov_imm64(9, 200);
    let again = a.pos();
    a.ldr_w(5, 8, 0);
    a.str_w(6, 8, 0);
    a.ldr_w(7, 8, 0);
    a.cmp_reg(5, 7);
    a.b_cond_rel(1, 3); // b.ne past the loop, with x9 above 0
    a.subs_imm(9, 9, 1);
    a.b_cond_rel(1, again as i32 - a.pos() as i32);
    a.print_hex64(9);

    a.mov_imm64(8, FLASH);
    a.ldr_w(3, 8, 0);
    a.mov_imm64(4, MARKER as u64);
    a.cmp_reg(3, 4);
    let to_second_boot = a.pos();
    a.emit(0);

    for word in [0x0040_0040, MARKER, 0x00ff_00ff] {
        a.mov_imm64(5, word as u64);
        a.str_w(5, 8, 0);
    }
    a.print_str(b"programmed\n");
    a.psci_reset();

    let distance = (a.pos() - to_second_boot) as u32;
    a.patch(to_second_boot, 0x5400_0000 | distance << 5); // b.eq
    a.print_str(b"found\n");
    a.psci_power_off();
    a.build()
}

#[test]
fn firmware_runs_from_rom_and_keeps_variables_across_reset() {
    let dir = TempDir::new("firmware");
    let code = dir.write("code.fd", &firmware());
    let code = format!("if=pflash,format=raw,readonly=on,file={}", code.display());
    let checked = "rom 00000000edfe0dd0\n0000000000000000\n";
    let expected = format!("{checked}programmed\n{checked}found\n");

    for mode in ["nojit", "t1-sync", "jit-sync"] {
        let name = format!("vars-{mode}.fd");
        let variables = dir.write(&name, &[]);
        let file = std::fs::File::options().write(true).open(&variables);
        file.unwrap().set_len(FLASH_SIZE).unwrap();
        let drive = format!("if=pflash,format=raw,file={}", variables.display());

        let args = ["-m", "128", "-drive", &code, "-drive", &drive];
        let output = armemu_env(&args, &[("ARMEMU_DEBUG", mode)], Duration::from_secs(30));
        assert!(output.status.success(), "{mode}: {output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{mode}");
        let stored = std::fs::read(&variables).unwrap();
        assert_eq!(stored[..4], MARKER.to_le_bytes(), "{mode}");
    }
}

#[test]
fn variables_survive_a_reset_without_a_file() {
    let dir = TempDir::new("firmware-bios");
    let code = dir.write("code.fd", &firmware());
    let args = ["-m", "128", "-bios", code.to_str().unwrap()];
    let output = armemu_env(&args, &[], Duration::from_secs(30));
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        text.contains("programmed\n") && text.ends_with("found\n"),
        "{text}"
    );
}

#[test]
fn rejects_unusable_images() {
    let dir = TempDir::new("firmware-reject");
    let code = dir.write("code.fd", &firmware());
    let small = dir.write("small.fd", &[0; 4096]);
    let large = dir.write("large.fd", &[]);
    let file = std::fs::File::options().write(true).open(&large);
    file.unwrap().set_len(FLASH_SIZE + 1).unwrap();

    let variables = format!("if=pflash,unit=1,format=raw,file={}", small.display());
    let code = code.to_str().unwrap();
    let cases: [(&[&str], &str); 2] = [
        (&["-bios", code, "-drive", &variables], "expected a 64 MiB"),
        (&["-bios", large.to_str().unwrap()], "larger than a 64 MiB"),
    ];
    for (args, message) in cases {
        let output = armemu_env(args, &[], Duration::from_secs(30));
        assert!(!output.status.success());
        let errors = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(errors.contains(message), "{errors}");
    }
}
