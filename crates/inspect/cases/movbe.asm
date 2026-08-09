--------
movbe ax, [rdi]
movbe eax, [rdi + 4]
movbe rax, [rdi + 8]
movbe [rdi + 0x10], cx
movbe [rdi + 0x14], ecx
movbe [rdi + 0x18], rcx
hlt
