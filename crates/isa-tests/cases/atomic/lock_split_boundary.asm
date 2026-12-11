[init.reg]
rdi = 0x10000ffc

[init.map]
0x10000000 = rw, 8192

[init.mem]
0x10000ffb = AA FF FF FF FF 00 00 00 00 BB

[expect.reg]
r8 = 0xffffffff
r9 = 1
r10 = 0x200000001
r11 = 0x300000000

[expect.mem]
0x10000ffb = AA 00 00 00 00 03 00 00 00 BB

--------
; Carry across the boundary, then test both outcomes of CMPXCHG.
mov r8d, 1
lock xadd qword [rdi], r8
mov rax, 0x100000000
mov rcx, 0x200000001
lock cmpxchg qword [rdi], rcx
setz r9b
lock cmpxchg qword [rdi], rcx
mov r10, rax

; Repeat past the alignment patch threshold, then access each half directly.
mov ecx, 64
.again:
lock neg qword [rdi]
dec ecx
jnz .again
lock sub dword [rdi], 1
lock inc byte [rdi + 4]
mov r11, [rdi]
hlt
