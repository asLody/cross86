; Test NEG, NOT, and sign-extension instructions.
;
; Covers: neg_rm64, neg_rm32, not_rm64, not_rm32,
;         cbw, cwd, cwde, cdqe, cdq, cqo

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 05 00 00 00 00 00 00 00
0x10000008 = FF 00 FF 00 00 00 00 00

[expect.reg]
rax = 0xFFFFFFFFFFFFFF80
rbx = 0xFFFFFFFFFFFFFFFB
rcx = 0x00000000FFFFFFFC
rdx = 0xFFFFFFFFFFFFFFFF
r8  = 0x00000000000000FF
r9  = 0x00000000FF00FF00

[expect.mem]
0x10000000 = FB FF FF FF FF FF FF FF
0x10000008 = 00 FF 00 FF 00 00 00 00

--------
; --- NEG ---
mov rbx, 5
neg rbx                     ; rbx = 0xFFFFFFFFFFFFFFFB

mov ecx, 4
neg ecx                     ; rcx = 0x00000000FFFFFFFC

neg qword [rdi]             ; [rdi] = 0 - 5 = 0xFFFFFFFFFFFFFFFB

; --- NOT ---
mov r8, 0xFFFFFFFFFFFFFF00
not r8                      ; r8 = 0x00000000000000FF

not dword [rdi + 8]         ; ~0x00FF00FF = 0xFF00FF00
mov r9d, dword [rdi + 8]    ; r9 = 0x00000000FF00FF00

; --- Sign extension chain ---
; Start: AL=0x80, AH=0x00
mov rax, 0x123456789ABC0080

cbw                         ; AX = sign_extend(AL=0x80) = 0xFF80
                            ; RAX = 0x123456789ABCFF80

cwde                        ; EAX = sign_extend(AX=0xFF80) = 0xFFFFFF80
                            ; RAX = 0x00000000FFFFFF80

cdqe                        ; RAX = sign_extend(EAX=0xFFFFFF80) = 0xFFFFFFFFFFFFFF80

cqo                         ; RDX = sign_extend(RAX<0) = 0xFFFFFFFFFFFFFFFF

hlt
