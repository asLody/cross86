; A deferred full write followed by a partial (8-bit) write to the same
; register, then a faulting full overwrite. The partial write merges 0xFF
; into AL so the architecturally-correct pre-fault RAX is 0x12FF, not the
; producer's immediate 0x1234. dead_writes must not elide the producer with a
; recovery that reconstructs the pre-partial value.
;   mov eax, 0x1234  ; 5 bytes, rip 0  (deferred producer, recovery = 0x1234)
;   mov al, 0xFF     ; 2 bytes, rip 5  (partial write -> RAX = 0x12FF)
;   mov rax, [rcx]   ; 3 bytes, rip 7  (faulting full overwrite, rcx = 0)
[init.reg]
rax = 0xDEAD
rcx = 0

[expect.fault]
signal = sigsegv
address = 0
rip = 7

[expect.reg]
rax = 0x12FF
rcx = 0
--------
mov eax, 0x1234
mov al, 0xFF
mov rax, [rcx]
