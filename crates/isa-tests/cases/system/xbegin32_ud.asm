; XBEGIN rel32 must #UD when RTM is not exposed by CPUID.
; Covers: xbegin_rel32

[expect.fault]
signal = sigill
rip = 0

--------
db 0xC7, 0xF8, 0x00, 0x00, 0x00, 0x00
