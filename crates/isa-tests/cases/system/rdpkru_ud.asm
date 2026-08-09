; RDPKRU must #UD when OSPKE is not exposed by CPUID.
; Covers: rdpkru

[init.reg]
rcx = 0

[expect.fault]
signal = sigill
rip = 0

--------
rdpkru
