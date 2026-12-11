[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00 22 22 22 22 11 11 11 11 44 44 44 44 33 33 33 33 55 55 55 55 AA AA AA AA 66 66 66 66 BB BB BB BB 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

[expect.reg]
rax = 0xAAAAAAAA55555555
rdx = 0xBBBBBBBB66666666

[expect.mem]
0x10000000 = 03 00 00 00 04 00 00 00 00 00 00 00 00 00 00 00 66 66 66 66 55 55 55 55 88 88 88 88 77 77 77 77 55 55 55 55 AA AA AA AA 66 66 66 66 BB BB BB BB 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 01 01 01 01 01 00 00 00 01 01 01 01 01 00 00
--------
lea rsi, [rdi + 64]

; CMPXCHG8B success: preserve CF=0,SF=1,OF=1 and set ZF=1
mov eax, 0x7fffffff
add eax, 1
mov eax, 1
mov edx, 2
mov ebx, 3
mov ecx, 4
cmpxchg8b [rdi]
setc byte [rsi + 0]
sets byte [rsi + 1]
seto byte [rsi + 2]
setz byte [rsi + 3]

; CMPXCHG8B failure: preserve CF=1,SF=1,OF=0 and set ZF=0
mov eax, 1
cmp eax, 2
mov eax, 9
mov edx, 8
mov ebx, 0x12345678
mov ecx, 0x9abcdef0
cmpxchg8b [rdi]
setc byte [rsi + 4]
sets byte [rsi + 5]
seto byte [rsi + 6]
setz byte [rsi + 7]

; CMPXCHG16B success: preserve CF=0,SF=1,OF=1 and set ZF=1
mov eax, 0x7fffffff
add eax, 1
mov rax, 0x1111111122222222
mov rdx, 0x3333333344444444
mov rbx, 0x5555555566666666
mov rcx, 0x7777777788888888
cmpxchg16b [rdi + 16]
setc byte [rsi + 8]
sets byte [rsi + 9]
seto byte [rsi + 10]
setz byte [rsi + 11]

; CMPXCHG16B failure: preserve CF=1,SF=1,OF=0 and set ZF=0
mov eax, 1
cmp eax, 2
mov rax, 0
mov rdx, 1
mov rbx, 0x1234
mov rcx, 0x5678
cmpxchg16b [rdi + 32]
setc byte [rsi + 12]
sets byte [rsi + 13]
seto byte [rsi + 14]
setz byte [rsi + 15]
hlt
