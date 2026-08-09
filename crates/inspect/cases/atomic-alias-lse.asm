features = LSE
--------
lock xadd qword [rax], rax
lock cmpxchg qword [rax], rax
lock cmpxchg qword [rax + 8], rdx
lock xadd dword [rax], eax
lock cmpxchg dword [rax], eax
lock cmpxchg dword [rax + 4], esi
hlt
