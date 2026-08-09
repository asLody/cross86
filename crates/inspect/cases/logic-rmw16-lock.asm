--------
lock and word [rax], bx
lock or word [rax], 1234h
lock xor word [rax], 55h
hlt
