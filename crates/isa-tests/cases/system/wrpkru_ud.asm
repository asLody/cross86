; WRPKRU must #UD when OSPKE is not exposed by CPUID.
; Covers: wrpkru

[init.reg]
rax = 1
rcx = 0
rdx = 0

[expect.fault]
signal = sigill
rip = 0

--------
wrpkru
