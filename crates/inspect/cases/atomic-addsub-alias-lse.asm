features = LSE
--------
lock add qword [rax], rax
lock add dword [rax], eax
lock sub qword [rcx], rcx
lock sub dword [rcx], ecx
hlt
