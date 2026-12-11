; WAITPKG scalar coverage in 64-bit guest mode.
; Covers: umonitor_r64, umwait_r64, tpause_r64

[profile]
has wfxt

[init.reg]
rdi = 0x700000030000

[init.map]
0x700000030000 = rw, 4096

[expect.mem]
0x700000030100 = 92 01 00 00 02 00 00 00 02 00 00 00

--------
mov rdx, rdi
mov bl, 0x7f
add bl, 1
db 0xf3, 0x48, 0x0f, 0xae, 0xf2 ; umonitor rdx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [rdi + 0x100], eax

mov rcx, 1
mov eax, 0
mov edx, 0
mov bl, 0x7f
add bl, 1
db 0xf2, 0x48, 0x0f, 0xae, 0xf1 ; umwait rcx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [rdi + 0x104], eax

mov rcx, 1
mov eax, 0
mov edx, 0
mov bl, 0x7f
add bl, 1
db 0x66, 0x48, 0x0f, 0xae, 0xf1 ; tpause rcx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [rdi + 0x108], eax

hlt
