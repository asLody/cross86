bits 64

    mov rsi, rdi
    mov r13, [rsi]

process:
    mov eax, [rsi + 0x10]
    test r13, r13
    jz done
    mov rsi, r13
    mov r13, [r13]
    jmp process

done:
    ret
