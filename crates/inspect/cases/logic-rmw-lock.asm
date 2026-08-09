--------
lock or qword [rax], 12345678h
lock or dword [rax], 7
lock xor qword [rax], 55h
lock xor dword [rax], 55h
hlt
--------
lock and qword [rax], rbx
lock and dword [rax], ecx
lock or qword [rax], rdx
lock or dword [rax], ecx
lock xor qword [rax], rdx
lock xor dword [rax], ecx
hlt
