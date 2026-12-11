; A sixteenth instruction byte after fifteen legacy prefixes exceeds the
; architectural instruction-length limit and must raise #GP, not #UD.

[expect.fault]
signal = sigsegv
rip = 0

--------
times 15 db 0x66
nop
hlt
