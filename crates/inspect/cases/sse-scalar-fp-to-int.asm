features = FRINTTS
--------
cvttss2si eax, xmm0
cvttss2si rbx, dword [rax]
cvtss2si ecx, xmm1
cvtss2si rdx, dword [rax]
cvttsd2si esi, xmm2
cvttsd2si rdi, qword [rax]
cvtsd2si r8d, xmm3
cvtsd2si r9, qword [rax]
hlt
