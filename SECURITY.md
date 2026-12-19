# Security Policy

## Supported Versions

Security fixes target the latest minor release series:

| Version | Supported |
|---|---|
| `0.8.x` | Yes |
| `< 0.8.0` | No |

## Threat Model & Current Status

`a64box` is designed as a security boundary — guest instructions, memory,
firmware, disk images, and device inputs are treated as untrusted — **but it
has not yet undergone a formal external security audit.**

Until a security review exists:

- Run each guest as an unprivileged user with no access to sensitive host files.
- Apply cgroup memory and CPU limits; `a64box` sets none itself.
- Keep `-s` and `-gdb` disabled in production (the GDB server has no authentication).
- Do not boot untrusted kernels, firmware, or disk images on hosts that hold secrets.
- TAP networking (`-netdev tap`) passes the guest's raw Ethernet frames to the
  host interface without inspection or limits; a64box does not filter TAP
  traffic. Isolate untrusted TAP guests with host-side bridge or firewall
  rules, or use `user`-mode networking, which applies connection, buffer and
  fragment limits in a64box.

See [DESIGN.md](DESIGN.md#security) and [doc/admin-guide.md](doc/admin-guide.md#security)
for the security architecture and operational guidance.

## Reporting a Vulnerability

Please report suspected security vulnerabilities **privately** using
[GitHub Security Advisories](https://github.com/jgarzik/a64box/security/advisories/new)
rather than opening a public issue.

When reporting, please include as much of the following as you can:

- `a64box --version` (or commit hash) and host environment (kernel, CPU, `-accel` mode).
- Exact command line and minimal reproducer (guest image, QCOW2 image, instruction sequence, or packet capture).
- Impact description (host crash/panic, memory corruption, sandbox/path escape, DoS).

Reports will be acknowledged and triaged as promptly as possible, and
coordinated disclosure will be arranged once a fix is ready.
