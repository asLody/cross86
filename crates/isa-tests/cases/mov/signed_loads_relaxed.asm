[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 80 7f 00 80 ff 7f 00 00 00 00 00 80

[init.reg]
rdi = 0x10000000
rcx = 2

[expect.reg]
rax = 0xffff8000
r8 = 0xffffff80
r9 = 0xffffffffffffff80
r10 = 0xffff8000
r11 = 0xffffffffffff8000
r12 = 0xffffffff80000000
r13 = 0x7f
r14 = 0x7fff
r15 = 1

--------
movsx r8d, byte [rdi]
movsx r9, byte [rdi+rcx-2]
movsx r10d, word [rdi+2]
movsx r11, word [rdi+rcx]
movsxd r12, dword [rdi+8]
movsx r13d, byte [rdi+1]
movsx r14, word [rdi+rcx*2]
movsx eax, word [rdi+2]
mov [rdi+16], eax
cmp eax, 0x7b0c
jg failed
mov r15, 1
failed:
hlt
