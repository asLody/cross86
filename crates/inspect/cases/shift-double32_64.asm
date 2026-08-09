--------
shld rax, rbx, 1
shrd rcx, rdx, 1

shld eax, edx, 1
shrd ebx, esi, 1

shld r8, r9, cl
shrd r10, r11, cl

shld r12d, r13d, cl
shrd r14d, r15d, cl

shld qword [rsi], rbx, 1
shrd qword [rsi + 8], rbx, 1

shld dword [rsi + 16], r8d, cl
shrd dword [rsi + 20], r9d, cl

hlt
