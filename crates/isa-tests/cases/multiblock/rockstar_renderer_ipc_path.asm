; SocialClubHelper renderer IPC critical-path regression.
; Source image SHA-256:
; e12f437786fe259aafb664754701aa61c554e46a368a1a4f2bc03ca3f6b58068
;
; The five blocks at the end start with the exact bytes copied from these RVAs:
;   0x451c0..0x451e7  signed multiply/divide and ADD-produced ZF
;   0x46a20..0x46a30  IPC payload selection and r32 zero-extension
;   0x47271..0x47288  renderer object/flag gate
;   0x45174/0x46ace   MOVSXD object adjustment
;   0x45198..0x451a1  TEST/Jcc and AND r32 zero-extension
; Synthetic observer branches are part of the byte blocks; RET is appended by
; this harness so each block can be called with multiple input states.

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rax = 0

--------
mov r11, 0x10000000

; 0x451c0..0x451e7: zero and one-element paths.
mov r15, r11
mov r14, 0x6666666666666667
mov rbx, 0xffffffff89abcdef
mov qword [r15], 0x1000
mov qword [r15 + 8], 0x1000
lea rax, [rel .vector_count_block]
call rax
cmp r13d, 2
jne .fail_vector_zero
test rdx, rdx
jne .fail_vector_zero
cmp r12d, 0x89abcdef
jne .fail_vector_zero

mov qword [r15 + 8], 0x1028
lea rax, [rel .vector_count_block]
call rax
cmp r13d, 1
jne .fail_vector_one
cmp rdx, 1
jne .fail_vector_one

; 0x46a20..0x46a30: payload and null paths.
mov rax, 0x000003a400a46500
mov [r11 + 0x100], rax
lea rsi, [r11 + 0x100]
mov r15, 0xaaaabbbb000003fc
mov rbx, 0x1111222233334444
lea rax, [rel .message_select_block]
call rax
mov rdx, 0x000003a400a46500
cmp r9, rdx
jne .fail_message_payload
cmp r8d, 0x3fc
jne .fail_message_payload

xor esi, esi
lea rax, [rel .message_select_block]
call rax
cmp r9, rbx
jne .fail_message_null
cmp r8d, 0x3fc
jne .fail_message_null

; 0x47271..0x47288: null, disabled, and enabled gate paths.
lea rcx, [r11 + 0x200]
xor esi, esi
mov qword [rcx + 0x68], 0
lea rax, [rel .ipc_gate_block]
call rax
cmp r13d, 2
jne .fail_gate_null

lea rdx, [r11 + 0x300]
mov [rcx + 0x68], rdx
mov byte [rdx + 0x58], 0
lea rax, [rel .ipc_gate_block]
call rax
cmp r13d, 2
jne .fail_gate_disabled
mov byte [rdx + 0x58], 1
lea rax, [rel .ipc_gate_block]
call rax
cmp r13d, 1
jne .fail_gate_enabled

; 0x45174/0x46ace: positive and negative MOVSXD adjustments.
lea rdx, [r11 + 0x500]
lea rcx, [r11 + 0x600]
mov [rdx + 8], rcx
mov dword [rcx + 4], 0x20
mov rbx, 0x1122334455667788
mov [r11 + 0x528], rbx
lea rax, [rel .object_adjust_block]
call rax
cmp rax, rbx
jne .fail_object_positive

lea rdx, [r11 + 0x500]
lea rcx, [r11 + 0x610]
mov [rdx + 8], rcx
mov dword [rcx + 4], -0x20
mov rbx, 0x8877665544332211
mov [r11 + 0x4e8], rbx
lea rax, [rel .object_adjust_block]
call rax
cmp rax, rbx
jne .fail_object_negative

; 0x45198..0x451a1: set and clear TEST/Jcc paths.
mov rsi, 0xffffffff12345678
lea rax, [rel .context_flag_block]
call rax
cmp r13d, 1
jne .fail_context_set
cmp rsi, 0x12345670
jne .fail_context_set

mov rsi, 0xffffffff12345670
lea rax, [rel .context_flag_block]
call rax
cmp r13d, 2
jne .fail_context_clear
mov rdx, 0xffffffff12345670
cmp rsi, rdx
jne .fail_context_clear

xor eax, eax
hlt

.fail_vector_zero:      mov eax, 1
                        hlt
.fail_vector_one:       mov eax, 2
                        hlt
.fail_message_payload:  mov eax, 3
                        hlt
.fail_message_null:     mov eax, 4
                        hlt
.fail_gate_null:        mov eax, 5
                        hlt
.fail_gate_disabled:    mov eax, 6
                        hlt
.fail_gate_enabled:     mov eax, 7
                        hlt
.fail_object_positive:  mov eax, 8
                        hlt
.fail_object_negative:  mov eax, 9
                        hlt
.fail_context_set:      mov eax, 10
                        hlt
.fail_context_clear:    mov eax, 11
                        hlt

align 16
.vector_count_block:
db 0x4d,0x8b,0x0f,0x49,0x8b,0xc6,0x49,0x8b,0x4f,0x08
db 0x44,0x8b,0xe3,0x49,0x2b,0xc9,0x48,0xf7,0xe9,0x48,0xc1,0xfa,0x04
db 0x48,0x8b,0xc2,0x48,0xc1,0xe8,0x3f,0x48,0x03,0xd0
db 0x0f,0x84,0x08,0x00,0x00,0x00,0x41,0xbd,0x01,0x00,0x00,0x00
db 0xeb,0x06,0x41,0xbd,0x02,0x00,0x00,0x00,0x90
ret

align 16
.message_select_block:
db 0x48,0x85,0xf6,0x74,0x05,0x4c,0x8b,0x0e,0xeb,0x03
db 0x4c,0x8b,0xcb,0x45,0x8b,0xc7,0x90
ret

align 16
.ipc_gate_block:
db 0x48,0x8b,0x79,0x68,0x48,0x85,0xff,0x0f,0x84,0x12,0x00,0x00,0x00
db 0x40,0x38,0x77,0x58,0x0f,0x84,0x08,0x00,0x00,0x00
db 0x41,0xbd,0x01,0x00,0x00,0x00,0xeb,0x06
db 0x41,0xbd,0x02,0x00,0x00,0x00,0x90
ret

align 16
.object_adjust_block:
db 0x48,0x8b,0x42,0x08,0x48,0x83,0xc2,0x08,0x48,0x63,0x48,0x04
db 0x48,0x03,0xca,0x48,0x8b,0x01,0x90
ret

align 16
.context_flag_block:
db 0x40,0xf6,0xc6,0x08,0x74,0x0b,0x83,0xe6,0xf7
db 0x41,0xbd,0x01,0x00,0x00,0x00,0xeb,0x06
db 0x41,0xbd,0x02,0x00,0x00,0x00,0x90
ret

; Unreachable format sentinel: isa-tests requires the complete image to end
; in HLT even when callable helpers follow the reachable HLT exits above.
hlt
