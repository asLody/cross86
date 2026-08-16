; XGETBV must #UD before checking ECX when the synthetic host profile lacks
; XSAVE/OSXSAVE support.
; Covers: xgetbv

[init.reg]
rax = 0x55
rcx = 1

[expect.fault]
signal = sigill
rip = 0

[expect.reg]
rax = 0x55
rcx = 1

--------
xgetbv
