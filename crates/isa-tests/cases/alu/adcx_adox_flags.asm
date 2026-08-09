; Test ADCX / ADOX flag preservation semantics.
;
; ADCX updates only CF.
; ADOX updates only OF.

[init.reg]
rdi = 0x10000000
rbx = 0
r12 = 0

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rbx = 0
r12 = 1

[expect.mem]
0x10000000 = 97 01 97 01 01 97 01 97 00 01

--------
; Establish OF=1, SF=1, AF=1, PF=1, CF=1.
mov eax, 0x7FFFFFFF
add eax, 1
stc

lahf
movzx eax, ah
mov byte [rdi + 0], al
seto byte [rdi + 1]

mov ebx, 0xFFFFFFFF
mov ecx, 0
adcx ebx, ecx

lahf
movzx eax, ah
mov byte [rdi + 2], al
seto byte [rdi + 3]
setc byte [rdi + 4]

; Re-establish the same starting flags for ADOX.
mov eax, 0x7FFFFFFF
add eax, 1
stc

lahf
movzx eax, ah
mov byte [rdi + 5], al
seto byte [rdi + 6]

mov r12d, 0
mov r13d, 0
adox r12d, r13d

lahf
movzx eax, ah
mov byte [rdi + 7], al
seto byte [rdi + 8]
setc byte [rdi + 9]

hlt
