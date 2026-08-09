; XLAT must use AL as an unsigned index and preserve guest flags.
; Covers: xlat_m8

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff 00

[expect.reg]
r9 = 0x44
r11 = 0

--------
mov rbx, rdi
mov eax, 3
mov r13d, 5
cmp r13d, 7
pushfq
pop r8
xlatb
movzx r9, al
pushfq
pop r14
mov r11, r8
xor r11, r14
hlt
