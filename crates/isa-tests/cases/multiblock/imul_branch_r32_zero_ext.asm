[init.map]
0x10000000 = rw, 4096

[expect.reg]
rax = 0

--------
mov r11, 0x10000000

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
mov r9, [r15]
mov rax, r14
mov rcx, [r15 + 8]
mov r12d, ebx
sub rcx, r9
imul rcx
sar rdx, 4
mov rax, rdx
shr rax, 63
add rdx, rax
je .vc_zero
mov r13d, 1
jmp .vc_done
.vc_zero:
mov r13d, 2
.vc_done:
ret

align 16
.message_select_block:
test rsi, rsi
je .ms_null
mov r9, [rsi]
jmp .ms_done
.ms_null:
mov r9, rbx
.ms_done:
mov r8d, r15d
ret

align 16
.ipc_gate_block:
mov rdi, [rcx + 0x68]
test rdi, rdi
je .ig_off
cmp byte [rdi + 0x58], sil
je .ig_off
mov r13d, 1
jmp .ig_done
.ig_off:
mov r13d, 2
.ig_done:
ret

align 16
.object_adjust_block:
mov rax, [rdx + 8]
add rdx, 8
movsxd rcx, dword [rax + 4]
add rcx, rdx
mov rax, [rcx]
ret

align 16
.context_flag_block:
test sil, 8
je .cf_clear
and esi, -9
mov r13d, 1
jmp .cf_done
.cf_clear:
mov r13d, 2
.cf_done:
ret

hlt
