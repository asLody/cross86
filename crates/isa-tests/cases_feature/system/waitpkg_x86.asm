; WAITPKG scalar coverage in 32-bit guest mode.
; Covers: umonitor_r16, umonitor_r32, umwait_r32, tpause_r32

[profile]
has wfxt

@guest_mode x86

[init.map]
0x10000 = rw, 4096

[expect.mem]
0x10100 = 92 01 00 00 92 01 00 00 02 00 00 00 02 00 00 00

--------
mov dx, 0x4000
mov bl, 0x7f
add bl, 1
db 0x66, 0xf3, 0x0f, 0xae, 0xf2 ; umonitor dx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [0x10100], eax

mov edx, 0x4004
mov bl, 0x7f
add bl, 1
db 0xf3, 0x0f, 0xae, 0xf2 ; umonitor edx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [0x10104], eax

mov ecx, 1
mov eax, 0
mov edx, 0
mov bl, 0x7f
add bl, 1
db 0xf2, 0x0f, 0xae, 0xf1 ; umwait ecx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [0x10108], eax

mov ecx, 1
mov eax, 0
mov edx, 0
mov bl, 0x7f
add bl, 1
db 0x66, 0x0f, 0xae, 0xf1 ; tpause ecx
lahf
seto cl
movzx eax, ah
movzx ecx, cl
shl ecx, 8
or eax, ecx
mov [0x1010c], eax

hlt
