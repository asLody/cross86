; Covers: cmpxchg_rm32_r32 failed register destination keeps high 32 bits.

[init.reg]
rax = 0x227236b0076f0f30
rbx = 0xba3d8eb67070c7fd
rbp = 0x4169d7c9c0d84e9a

[expect.reg]
rax = 0x000000007070c7fd
rbx = 0xba3d8eb67070c7fd
rbp = 0x4169d7c9c0d84e9a

--------
cmpxchg ebx, ebp
hlt
