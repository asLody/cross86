features = LSE
--------
lock add qword [rdi], rax
lock sub dword [rsi], ecx
lock xadd qword [rdi], rbx
lock cmpxchg qword [rdi], rdx
hlt
