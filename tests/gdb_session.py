"""What tools/check-gdb lets GDB do with tests/watch.S, inside GDB."""

import os

import gdb


def run(command):
    """Runs a command that moves the guest and tells where it stopped."""
    gdb.execute(command, to_string=True)
    offset = int(gdb.parse_and_eval("$pc - (long)&loop"))
    print(f"{command}: thread {gdb.selected_thread().num} at loop{offset:+#x}")


def show(*expressions):
    for expression in expressions:
        print(f"{expression} = {gdb.parse_and_eval(expression)}")


def quiet(command):
    gdb.execute(command, to_string=True)


LONG = "*(long *)((long)&buffer + 16)"

quiet("set confirm off")
quiet(f"target remote {os.environ['ADDRESS']}")
# The comparison starts here: only QEMU has a boot loader to stop in.
print("connected", flush=True)
quiet("break loop")
run("continue")
run("stepi")
run("stepi 3")
run("next")
show("$x10", "$sp", "$v0.d.u[0]", "$cpsr & 15")
quiet("delete")

# Hardware watchpoints, as GDB sets them by default.
for command in [f"watch {LONG}", f"rwatch {LONG}", f"awatch {LONG}"]:
    quiet(command)
    run("continue")
    show(LONG)
    run("continue")
    show(LONG, "$x10")
    quiet("delete")

# Without them GDB steps the guest and compares the value itself.
quiet("set can-use-hw-watchpoints 0")
quiet(f"watch {LONG}")
run("continue")
show(LONG)
quiet("delete")

# GDB evaluates the condition at every stop.
quiet("hbreak loop if $x10 % 10 == 0")
run("continue")
show("$x10 % 10")
quiet("delete")

quiet("set var $x10 = 0x1234")
quiet(f"set var {LONG} = 0x5678")
show("$x10", LONG)
quiet("detach")
