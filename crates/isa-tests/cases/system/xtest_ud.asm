; XTEST must #UD when RTM is not exposed by CPUID.
; Covers: xtest

[expect.fault]
signal = sigill
rip = 0

--------
xtest
