; A narrow dividend still faults on a zero 32-bit divisor without writeback.
[init.reg]
rax = 0x1122334455667788
rdx = 0x9988776655443322
rbx = 0x1234567800000000
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 5

[expect.reg]
rax = 0x1122334455667788
rdx = 0
rbx = 0x1234567800000000
rflags = 0x8d7
--------
mov edx, 0
div ebx
hlt
