--------
lock add byte [rax], bl
lock add byte [rax], 7
lock sub byte [rax], bl
lock sub byte [rax], 7
hlt
