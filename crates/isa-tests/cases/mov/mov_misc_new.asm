; Decode coverage for newly added MOV/LEA/MOVSXD scalar forms.
; Covers: mov_{al,ax,eax,rax}_moffs{8,16,32,64},
;         mov_moffs{8,16,32,64}_{al,ax,eax,rax},
;         lea_r16_m, movsxd_r16_rm16,
;         mov_rm16_sreg, mov_r32m16_sreg, mov_r64m16_sreg,
;         mov_sreg_rm16, mov_sreg_r32m16, mov_sreg_r64m16

@exit trap

--------
hlt

mov al, [0x10000000]
mov byte [0x10000010], al
mov ax, [0x10000001]
mov word [0x10000012], ax
mov eax, [0x10000003]
mov dword [0x10000014], eax
mov rax, [0x10000008]
mov qword [0x10000018], rax
lea dx, [rsi + 0x23]
db 0x66, 0x63, 0x1F
mov ax, ds
mov eax, ds
mov rax, ds
mov ds, ax
mov ds, eax
