features = RCPC RCPC2
--------
adc qword [rax], rbx
adc dword [rax], 7
sbb qword [rax], 12345678h
sbb dword [rax], ecx
hlt
