[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 22 22 22 22 11 11 11 11 44 44 44 44 33 33 33 33 55 55 55 55 AA AA AA AA 66 66 66 66 BB BB BB BB

[expect.reg]
r8  = 1
r9  = 0
r10 = 1
r11 = 0
rax = 0xAAAAAAAA55555555
rdx = 0xBBBBBBBB66666666

[expect.mem]
0x10000000 = 03 00 00 00 04 00 00 00 00 00 00 00 00 00 00 00 66 66 66 66 55 55 55 55 88 88 88 88 77 77 77 77 55 55 55 55 AA AA AA AA 66 66 66 66 BB BB BB BB
--------
; CMPXCHG8B success
mov eax, 1
mov edx, 2
mov ebx, 3
mov ecx, 4
xor r8d, r8d
cmpxchg8b [rdi]
setz r8b

; CMPXCHG8B failure
mov eax, 9
mov edx, 8
xor r9d, r9d
cmpxchg8b [rdi]
setz r9b

; CMPXCHG16B success
mov rax, 0x1111111122222222
mov rdx, 0x3333333344444444
mov rbx, 0x5555555566666666
mov rcx, 0x7777777788888888
xor r10d, r10d
cmpxchg16b [rdi + 16]
setz r10b

; CMPXCHG16B failure
mov rax, 0
mov rdx, 1
mov rbx, 0x1234
mov rcx, 0x5678
xor r11d, r11d
cmpxchg16b [rdi + 32]
setz r11b
hlt
