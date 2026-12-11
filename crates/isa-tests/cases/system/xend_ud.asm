; XEND must #UD when RTM is not exposed by CPUID.
; Covers: xend

[expect.fault]
signal = sigill
rip = 0

--------
xend
