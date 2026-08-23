bits 64
default rel
global _start

%define SYS_write 1
%define SYS_exit 60

section .text
_start:
    lea rdi, [data_pool]
    lea rax, [rdi + 0x300]
    mov [rdi + 0x268], rax
    lea rax, [rdi + 0x600]
    mov [rdi + 0x508], rax
    mov dword [rdi + 0x604], 0x20
    mov rax, 0x1122334455667788
    mov [rdi + 0x528], rax
    mov dword [rdi + 0x614], -0x20
    mov rax, 0x8877665544332211
    mov [rdi + 0x4e8], rax
    mov rax, 0x000003a400a46500
    mov [rdi + 0x100], rax

    mov ebp, 10000
.loop:
    ; 0x451c0..0x451e7, zero and one-element paths.
    lea r15, [data_pool]
    mov r14, 0x6666666666666667
    mov rbx, 0xffffffff89abcdef
    mov qword [r15], 0x1000
    mov qword [r15 + 8], 0x1000
    lea rax, [vector_count_block]
    call rax
    cmp r13d, 2
    jne .fail_vector_zero
    test rdx, rdx
    jne .fail_vector_zero
    cmp r12d, 0x89abcdef
    jne .fail_vector_zero

    mov qword [r15 + 8], 0x1028
    lea rax, [vector_count_block]
    call rax
    cmp r13d, 1
    jne .fail_vector_one
    cmp rdx, 1
    jne .fail_vector_one

    ; 0x46a20..0x46a30, payload and null paths.
    lea rsi, [data_pool + 0x100]
    mov r15, 0xaaaabbbb000003fc
    mov rbx, 0x1111222233334444
    lea rax, [message_select_block]
    call rax
    mov rdx, 0x000003a400a46500
    cmp r9, rdx
    jne .fail_message_payload
    cmp r8d, 0x3fc
    jne .fail_message_payload

    xor esi, esi
    call rax
    cmp r9, rbx
    jne .fail_message_null
    cmp r8d, 0x3fc
    jne .fail_message_null

    ; 0x47271..0x47288, disabled and enabled IPC gate paths.
    lea rcx, [data_pool + 0x200]
    xor esi, esi
    mov byte [data_pool + 0x358], 0
    lea rax, [ipc_gate_block]
    call rax
    cmp r13d, 2
    jne .fail_gate_disabled
    mov byte [data_pool + 0x358], 1
    call rax
    cmp r13d, 1
    jne .fail_gate_enabled

    ; 0x45174/0x46ace, positive and negative MOVSXD adjustment.
    lea rdx, [data_pool + 0x500]
    lea rcx, [data_pool + 0x600]
    mov [rdx + 8], rcx
    lea rax, [object_adjust_block]
    call rax
    mov rcx, 0x1122334455667788
    cmp rax, rcx
    jne .fail_object_positive
    lea rdx, [data_pool + 0x500]
    lea rcx, [data_pool + 0x610]
    mov [rdx + 8], rcx
    lea rax, [object_adjust_block]
    call rax
    mov rcx, 0x8877665544332211
    cmp rax, rcx
    jne .fail_object_negative

    ; 0x45198..0x451a1, TEST/Jcc plus observable r32 zero extension.
    mov rsi, 0xffffffff12345678
    lea rax, [context_flag_block]
    call rax
    cmp r13d, 1
    jne .fail_context_set
    cmp rsi, 0x12345670
    jne .fail_context_set
    mov rsi, 0xffffffff12345670
    call rax
    cmp r13d, 2
    jne .fail_context_clear
    mov rdx, 0xffffffff12345670
    cmp rsi, rdx
    jne .fail_context_clear

    dec ebp
    jnz .loop

    lea rsi, [ok_message]
    mov edx, ok_message_len
    xor edi, edi
    jmp .finish

.fail_vector_zero:      mov edi, 1
                        jmp .failed
.fail_vector_one:       mov edi, 2
                        jmp .failed
.fail_message_payload:  mov edi, 3
                        jmp .failed
.fail_message_null:     mov edi, 4
                        jmp .failed
.fail_gate_disabled:    mov edi, 5
                        jmp .failed
.fail_gate_enabled:     mov edi, 6
                        jmp .failed
.fail_object_positive:  mov edi, 7
                        jmp .failed
.fail_object_negative:  mov edi, 8
                        jmp .failed
.fail_context_set:      mov edi, 9
                        jmp .failed
.fail_context_clear:    mov edi, 10
.failed:
    push rdi
    lea rsi, [fail_message]
    mov edx, fail_message_len
    pop rdi
.finish:
    push rdi
    mov eax, SYS_write
    mov edi, 1
    syscall
    mov eax, SYS_exit
    pop rdi
    syscall

align 16
vector_count_block:
    db 0x4d,0x8b,0x0f,0x49,0x8b,0xc6,0x49,0x8b,0x4f,0x08
    db 0x44,0x8b,0xe3,0x49,0x2b,0xc9,0x48,0xf7,0xe9,0x48,0xc1,0xfa,0x04
    db 0x48,0x8b,0xc2,0x48,0xc1,0xe8,0x3f,0x48,0x03,0xd0
    db 0x0f,0x84,0x08,0x00,0x00,0x00,0x41,0xbd,0x01,0x00,0x00,0x00
    db 0xeb,0x06,0x41,0xbd,0x02,0x00,0x00,0x00,0x90
    ret

align 16
message_select_block:
    db 0x48,0x85,0xf6,0x74,0x05,0x4c,0x8b,0x0e,0xeb,0x03
    db 0x4c,0x8b,0xcb,0x45,0x8b,0xc7,0x90
    ret

align 16
ipc_gate_block:
    db 0x48,0x8b,0x79,0x68,0x48,0x85,0xff,0x0f,0x84,0x12,0x00,0x00,0x00
    db 0x40,0x38,0x77,0x58,0x0f,0x84,0x08,0x00,0x00,0x00
    db 0x41,0xbd,0x01,0x00,0x00,0x00,0xeb,0x06
    db 0x41,0xbd,0x02,0x00,0x00,0x00,0x90
    ret

align 16
object_adjust_block:
    db 0x48,0x8b,0x42,0x08,0x48,0x83,0xc2,0x08,0x48,0x63,0x48,0x04
    db 0x48,0x03,0xca,0x48,0x8b,0x01,0x90
    ret

align 16
context_flag_block:
    db 0x40,0xf6,0xc6,0x08,0x74,0x0b,0x83,0xe6,0xf7
    db 0x41,0xbd,0x01,0x00,0x00,0x00,0xeb,0x06
    db 0x41,0xbd,0x02,0x00,0x00,0x00,0x90
    ret

section .rodata
ok_message: db "rockstar-ipc-path: ok", 10
ok_message_len equ $ - ok_message
fail_message: db "rockstar-ipc-path: fail", 10
fail_message_len equ $ - fail_message

section .data
align 16
data_pool: times 0x800 db 0
