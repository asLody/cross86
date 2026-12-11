; LODS must preserve guest flags in both plain and REP forms.
; Covers: lodsb_al_m8, lodsw_ax_m16, lodsd_eax_m32, lodsq_rax_m64

@exit trap

[init.map]
0x700000004000 = rw, 4096

[init.mem]
0x700000004000 = 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff 00

[expect.reg]
r10 = 0
r11 = 0
r12 = 0
r13 = 0
r14 = 0
r15 = 0x700000004000

--------
mov r15, 0x700000004000

mov rsi, r15
mov eax, 5
cmp eax, 7
pushfq
pop r8
lodsb
pushfq
pop r9
mov r10, r8
xor r10, r9

lea rsi, [r15 + 1]
mov eax, 5
cmp eax, 7
pushfq
pop r8
lodsw
pushfq
pop r9
mov r11, r8
xor r11, r9

lea rsi, [r15 + 3]
mov eax, 5
cmp eax, 7
pushfq
pop r8
lodsd
pushfq
pop r9
mov r12, r8
xor r12, r9

lea rsi, [r15 + 7]
mov eax, 5
cmp eax, 7
pushfq
pop r8
lodsq
pushfq
pop r9
mov r13, r8
xor r13, r9

mov rsi, r15
mov rcx, 2
mov eax, 5
cmp eax, 7
pushfq
pop r8
rep lodsb
pushfq
pop r9
mov r14, r8
xor r14, r9

hlt
