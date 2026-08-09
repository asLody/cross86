; Test 16-bit BOUND out-of-range trap in x86 mode.

@guest_mode x86

[init.reg]
rdi = 0x10010000
rax = 0x000000000000FFFA

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 = fb ff 0a 00

[expect.fault]
signal = sigsegv
trap = br
si_code = kernel
error_code = 0
rip = 0

--------
o16 bound ax, [edi]
