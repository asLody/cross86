--------
lock adc byte [rax], bl
lock adc word [rax], bx
lock adc dword [rax], ecx
lock adc qword [rax], rdx
lock sbb byte [rax], 7
lock sbb word [rax], 7
lock sbb dword [rax], 7
lock sbb qword [rax], 7
hlt
