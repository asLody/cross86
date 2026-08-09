; Covers: cmpxchg_rm32_r32 successful compare preserves full RAX while dst gets a 32-bit write.

[init.reg]
rax = 0x112233447070c7fd
rbx = 0xba3d8eb67070c7fd
rsi = 0x4169d7c9c0d84e9a

[expect.reg]
rax = 0x112233447070c7fd
rbx = 0x00000000c0d84e9a

--------
cmpxchg ebx, esi
hlt
