--------
lock and byte [rax], bl
lock or byte [rax], 12h
lock xor byte [rax], 55h
hlt
