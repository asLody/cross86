; REX.W does not change the architectural no-op behavior of the 0F 0D /r
; register form. Native x86 still executes it as a no-op.
; Covers: reservednop_rm64_r64_0f0d

[init.reg]
rax = 0x1122334455667788

[expect.reg]
rax = 0x1122334455667788

--------
db 0x48, 0x0F, 0x0D, 0xC0
hlt
