--------
lock xadd qword [rax], rax
lock xadd dword [rax], eax
lock cmpxchg qword [rax], rax
lock cmpxchg dword [rax], eax
lock cmpxchg qword [rax + 8], rdx
lock cmpxchg dword [rax + 4], esi
hlt
