; Native x86 executes the Mod=11b register encodings in the 0F 0D /r slot as
; architectural no-ops. They must not fault or modify registers.
; Covers: reservednop_rm32_r32_0f0d

[init.reg]
rax = 0x1122334455667788

[expect.reg]
rax = 0x1122334455667788

--------
db 0x0F, 0x0D, 0xC0
hlt
