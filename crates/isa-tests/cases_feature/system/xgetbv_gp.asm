; XGETBV with ECX != 0 must #GP when XG1 is not exposed.
; Covers: xgetbv

[profile]
has avx

[init.reg]
rax = 0x55
rdx = 0x66
rcx = 1

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rax = 0x55
rdx = 0x66
rcx = 1

--------
xgetbv
