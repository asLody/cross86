.text
.p2align 4
.globl native_ffs_sret_call
native_ffs_sret_call:
  // Incoming: RCX = FFS export, RDX = result buffer, R8 = explicit argument.
  // The x64 structure-return ABI prepends the hidden buffer to the arguments.
  // Entry RSP is 8 mod 16; reserve shadow space and align this CALL normally.
  subq $0x28, %rsp
  movq %rcx, %r11
  movq %rdx, %rcx
  movq %r8, %rdx
  movabsq $0x4141414141414141, %rax
  callq *%r11
  // Preserve the exact RAX returned by the entry thunk for the C assertion.
  addq $0x28, %rsp
  retq
