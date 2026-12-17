"""Run inside the Linux guest. Trace a child through three SIGTRAP stops."""

import ctypes as c
import os
import signal
import struct

TRACEME, CONT, SINGLESTEP = 0, 7, 9
GETREGSET, SETREGSET = 0x4204, 0x4205
PRSTATUS, HW_BREAK, HW_WATCH = 1, 0x402, 0x403
libc = c.CDLL(None, use_errno=True)
word = c.c_uint64()


def trace(request, pid, kind=0, data=None):
    if libc.ptrace(request, pid, kind, data) < 0:
        err = c.get_errno()
        raise OSError(err, os.strerror(err))


def stop(pid, expected):
    _, status = os.waitpid(pid, 0)
    if not os.WIFSTOPPED(status) or os.WSTOPSIG(status) != expected:
        raise RuntimeError(f"expected signal {expected}, wait status {status:#x}")


def regset(pid, request, kind, buf):
    iov = (c.c_size_t * 2)(c.addressof(buf), c.sizeof(buf))
    trace(request, pid, kind, c.byref(iov))


def pc(pid):
    regs = (c.c_uint64 * 34)()
    regset(pid, GETREGSET, PRSTATUS, regs)
    return regs[32]


def comparator(pid, kind, address, control):
    # user_hwdebug_state header and one user_hwdebug_reg.
    raw = struct.pack("<QQII", 0, address, control, 0)
    regset(pid, SETREGSET, kind, c.create_string_buffer(raw, len(raw)))


pid = os.fork()
if not pid:
    trace(TRACEME, 0)
    os.kill(os.getpid(), signal.SIGSTOP)
    word.value = 42
    os._exit(0 if word.value == 42 else 1)

stop(pid, signal.SIGSTOP)
trace(SINGLESTEP, pid)
stop(pid, signal.SIGTRAP)
address = pc(pid)
comparator(pid, HW_BREAK, address, 0x1e5)
trace(CONT, pid)
stop(pid, signal.SIGTRAP)
if pc(pid) != address:
    raise RuntimeError("breakpoint did not stop before the instruction")
comparator(pid, HW_BREAK, address, 0)
comparator(pid, HW_WATCH, c.addressof(word), 0x1ff5)
trace(CONT, pid)
stop(pid, signal.SIGTRAP)
comparator(pid, HW_WATCH, c.addressof(word), 0)
trace(CONT, pid)
if os.waitpid(pid, 0)[1] != 0:
    raise RuntimeError("child did not finish the watched store")
print("guest ptrace step, breakpoint and watchpoint passed")
