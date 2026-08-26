; Variable-count ROL with CL=0 preserves the logical carry flag. The lifter keeps
; carry in an inverted host representation for rotate flags; this case catches a
; zero-count rotate that updates that metadata without normalizing the host NZCV.

[init.reg]
rcx = 0
rdi = 0
rsi = 0
r8 = 0
rflags = 0x202

[expect.reg]
rcx = 0
rdi = 0
rsi = 0
r8 = 0
rflags = 0x246

--------
rol r8w, cl
adc rsi, rdi
hlt
