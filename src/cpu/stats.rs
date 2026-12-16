//! Run-time statistics for `A64BOX_STATS`: one line of counters a second
//! and, at intervals, a profile of where host time went in the guest.
//!
//! The profile samples the guest each time the CPU polls the board, which
//! is every fixed number of instructions, and charges the host time since
//! the previous sample to the current exception level and, at EL1, to the
//! current address. Slow instructions therefore weigh what they cost.

use super::TIMER_HZ;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write;

/// Seconds between profiles.
const PROFILE_PERIOD: u32 = 30;
/// Smallest share of host time, in percent, that lists an address.
const PROFILE_FLOOR: f64 = 0.02;
/// Hard cap on distinct EL1 profile buckets per window.
const MAX_KERNEL_BUCKETS: usize = 65_536;
/// Hard cap on distinct fallback opcode histogram buckets.
const MAX_FB_BUCKETS: usize = 512;

pub struct Stats {
    log: Box<dyn Write>,
    /// Timer value at which the next line is due, and of the last sample.
    due: u64,
    last: u64,
    lines: u32,
    /// Host time, in timer ticks, at EL0 and at EL1 since the last profile.
    levels: [u64; 2],
    /// The same for each sampled EL1 address, to 64 bytes.
    kernel: HashMap<u64, u64>,
    /// Fallback opcode counts keyed by `(tag_label, masked_opcode)` when stats are enabled.
    fb_ops: HashMap<(&'static str, u32), u64>,
}

impl Stats {
    pub fn new(log: Box<dyn Write>) -> Self {
        Self {
            log,
            due: 0,
            last: 0,
            lines: 0,
            levels: [0; 2],
            kernel: HashMap::with_capacity(256),
            fb_ops: HashMap::new(),
        }
    }

    /// Records one unlifted fallback opcode in the bounded histogram.
    #[inline]
    pub fn record_fb_op(&mut self, tag: &'static str, op: u32) {
        let key = (tag, op);
        if let Some(cnt) = self.fb_ops.get_mut(&key) {
            *cnt += 1;
        } else if self.fb_ops.len() < MAX_FB_BUCKETS {
            self.fb_ops.insert(key, 1);
        }
    }

    /// Formats the top unlifted fallback opcodes (if any) without clearing them.
    pub fn format_fb_top(&self, limit: usize) -> Option<String> {
        if self.fb_ops.is_empty() {
            return None;
        }
        let total: u64 = self.fb_ops.values().sum();
        let mut entries: Vec<_> = self.fb_ops.iter().map(|(&k, &v)| (k, v)).collect();
        entries.sort_unstable_by_key(|&(k, v)| (std::cmp::Reverse(v), k));
        let mut out = String::with_capacity(256);
        let _ = write!(out, "fb_top total={total}");
        for &((tag, op), cnt) in entries.iter().take(limit) {
            let pct = 100.0 * cnt as f64 / total.max(1) as f64;
            if op == 0 {
                let _ = write!(out, " {tag}={cnt}({pct:.1}%)");
            } else {
                let _ = write!(out, " {tag}:{op:08x}={cnt}({pct:.1}%)");
            }
        }
        out.push('\n');
        Some(out)
    }

    /// Flushes a final counter + fallback-top summary line (used at vCPU exit).
    pub fn write_final(&mut self, counters: &str) {
        let _ = writeln!(self.log, "{counters}");
        if let Some(top) = self.format_fb_top(24) {
            let _ = self.log.write_all(top.as_bytes());
        }
    }

    /// Records where the guest is at timer value `now`. Returns whether a
    /// line of counters is due.
    pub fn sample(&mut self, now: u64, el: u8, pc: u64) -> bool {
        let elapsed = now.saturating_sub(std::mem::replace(&mut self.last, now));
        self.levels[(el != 0) as usize] += elapsed;
        if el != 0 {
            let bucket = pc & !63;
            if let Some(slot) = self.kernel.get_mut(&bucket) {
                *slot += elapsed;
            } else if self.kernel.len() < MAX_KERNEL_BUCKETS {
                self.kernel.insert(bucket, elapsed);
            }
        }
        now >= self.due
    }

    /// Appends `counters` as one line, followed by a profile when due.
    pub fn write(&mut self, now: u64, counters: &str) {
        let text = self.render(now, counters);
        // A full disk must not stop the guest.
        let _ = self.log.write_all(text.as_bytes());
    }

    fn render(&mut self, now: u64, counters: &str) -> String {
        self.due = now + TIMER_HZ;
        self.lines += 1;
        let mut text = format!("{counters}\n");
        if self.lines.is_multiple_of(PROFILE_PERIOD) {
            text += &self.profile();
            if let Some(top) = self.format_fb_top(20) {
                text += &top;
            }
        }
        text
    }

    /// Shares of host time as percentages: both levels, then the hottest
    /// EL1 addresses. Starts the next profile.
    fn profile(&mut self) -> String {
        let total = (self.levels[0] + self.levels[1]).max(1) as f64;
        let share = |time: u64| 100.0 * time as f64 / total;
        let mut hot: Vec<_> = self.kernel.drain().collect();
        hot.sort_unstable_by_key(|&(pc, time)| (std::cmp::Reverse(time), pc));
        let mut text = String::with_capacity(256);
        let _ = write!(
            text,
            "profile el0={:.1} el1={:.1}",
            share(self.levels[0]),
            share(self.levels[1])
        );
        for &(pc, time) in hot
            .iter()
            .take_while(|entry| share(entry.1) >= PROFILE_FLOOR)
        {
            let _ = write!(text, " {pc:x}={:.2}", share(time));
        }
        self.levels = [0; 2];
        text.push('\n');
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_come_once_a_second() {
        let mut stats = Stats::new(Box::new(std::io::sink()));
        assert!(stats.sample(5, 1, 0));
        assert_eq!(stats.render(5, "a=1"), "a=1\n");
        assert!(!stats.sample(5 + TIMER_HZ - 1, 1, 0));
        assert!(stats.sample(5 + TIMER_HZ, 1, 0));
    }

    #[test]
    fn profile_charges_host_time_to_levels_and_addresses() {
        let mut stats = Stats::new(Box::new(std::io::sink()));
        stats.sample(100, 0, 0x40_0000);
        stats.sample(400, 1, 0xffff_8000_8001_0044);
        stats.sample(500, 1, 0xffff_8000_8001_0078);
        stats.sample(1000, 1, 0xffff_8000_8002_0000);
        // 100 ticks at EL0; 400 and 500 in two 64-byte blocks at EL1.
        assert_eq!(
            stats.profile(),
            "profile el0=10.0 el1=90.0 ffff800080020000=50.00 ffff800080010040=40.00\n"
        );
        // Each profile starts afresh, and negligible addresses are left out.
        stats.sample(1001, 1, 0xffff_8000_8003_0000);
        stats.sample(11_000, 0, 0);
        assert_eq!(stats.profile(), "profile el0=100.0 el1=0.0\n");
    }

    #[test]
    fn profile_follows_every_thirtieth_line() {
        let mut stats = Stats::new(Box::new(std::io::sink()));
        let profiles = (0..60)
            .filter(|&line| stats.render(line, "x").contains("profile"))
            .count();
        assert_eq!(profiles, 2);
    }

    #[test]
    fn kernel_profile_buckets_are_bounded() {
        let mut stats = Stats::new(Box::new(std::io::sink()));
        for i in 0..(MAX_KERNEL_BUCKETS as u64 + 100) {
            stats.sample(i + 1, 1, i * 64);
        }
        assert_eq!(stats.kernel.len(), MAX_KERNEL_BUCKETS);
    }

    #[test]
    fn fb_opcode_histogram_is_bounded_and_sorted() {
        let mut stats = Stats::new(Box::new(std::io::sink()));
        assert!(stats.format_fb_top(10).is_none());
        for i in 0..(MAX_FB_BUCKETS as u32 + 50) {
            stats.record_fb_op("simd:3same", i + 1);
        }
        assert_eq!(stats.fb_ops.len(), MAX_FB_BUCKETS);
        for _ in 0..9 {
            stats.record_fb_op("simd:3same", 42);
        }
        let line = stats.format_fb_top(3).unwrap();
        assert!(line.starts_with("fb_top total="));
        assert!(line.contains(" simd:3same:0000002a=10("));
    }
}
