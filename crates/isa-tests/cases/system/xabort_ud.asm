; XABORT must #UD when RTM is not exposed by CPUID.
; Covers: xabort_imm8

[expect.fault]
signal = sigill
rip = 0

--------
xabort 0x12
