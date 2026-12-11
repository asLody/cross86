; Test 32-bit BOUND out-of-range trap in x86 mode.

@guest_mode x86

[init.reg]
rdi = 0x10010000
rax = 0x0000000000000033

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 = 9c ff ff ff 32 00 00 00

[expect.fault]
signal = sigsegv
trap = br
si_code = kernel
error_code = 0
rip = 0

--------
bound eax, [edi]
