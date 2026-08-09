; 32-bit guest mappings must stay below 4G so legacy address forms use the real guest pointer.
; Covers: xlat_m8

@guest_mode x86

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 11 22 33 44 55 66 77 88

[init.reg]
rbx = 0x10000000

[expect.reg]
rax = 0x44

--------
mov al, 3
xlatb
movzx eax, al
hlt
