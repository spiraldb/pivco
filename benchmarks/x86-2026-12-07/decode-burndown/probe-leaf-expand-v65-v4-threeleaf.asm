
target/x86-prs/bin/probe-leaf-expand-v65-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fb70 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_>:
   6fb70:	55                   	push   rbp
   6fb71:	48 89 e5             	mov    rbp,rsp
   6fb74:	41 57                	push   r15
   6fb76:	41 56                	push   r14
   6fb78:	41 55                	push   r13
   6fb7a:	41 54                	push   r12
   6fb7c:	53                   	push   rbx
   6fb7d:	50                   	push   rax
   6fb7e:	44 0f b6 5d 18       	movzx  r11d,BYTE PTR [rbp+0x18]
   6fb83:	45 31 e4             	xor    r12d,r12d
   6fb86:	49 89 ca             	mov    r10,rcx
   6fb89:	48 89 c8             	mov    rax,rcx
   6fb8c:	48 83 e8 08          	sub    rax,0x8
   6fb90:	4c 0f 43 e0          	cmovae r12,rax
   6fb94:	4c 89 e0             	mov    rax,r12
   6fb97:	48 c1 e8 3d          	shr    rax,0x3d
   6fb9b:	0f 85 3a 02 00 00    	jne    6fddb <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x26b>
   6fba1:	49 c1 e4 03          	shl    r12,0x3
   6fba5:	48 8b 5d 20          	mov    rbx,QWORD PTR [rbp+0x20]
   6fba9:	44 89 4d d4          	mov    DWORD PTR [rbp-0x2c],r9d
   6fbad:	62 d2 7d 48 7a c1    	vpbroadcastb zmm0,r9d
   6fbb3:	0f b6 45 10          	movzx  eax,BYTE PTR [rbp+0x10]
   6fbb7:	62 f2 7d 48 7a c8    	vpbroadcastb zmm1,eax
   6fbbd:	62 d2 7d 48 7a d3    	vpbroadcastb zmm2,r11d
   6fbc3:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   6fbca:	73 0d                	jae    6fbd9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x69>
   6fbcc:	45 31 ff             	xor    r15d,r15d
   6fbcf:	31 c0                	xor    eax,eax
   6fbd1:	4d 89 d1             	mov    r9,r10
   6fbd4:	e9 cb 00 00 00       	jmp    6fca4 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x134>
   6fbd9:	45 31 ed             	xor    r13d,r13d
   6fbdc:	45 31 ff             	xor    r15d,r15d
   6fbdf:	4d 89 d1             	mov    r9,r10
   6fbe2:	eb 22                	jmp    6fc06 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x96>
   6fbe4:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fbeb:	00 00 00 00 00 
   6fbf0:	4c 89 e8             	mov    rax,r13
   6fbf3:	49 8d 8f 00 01 00 00 	lea    rcx,[r15+0x100]
   6fbfa:	49 89 c5             	mov    r13,rax
   6fbfd:	4c 39 c1             	cmp    rcx,r8
   6fc00:	0f 87 9e 00 00 00    	ja     6fca4 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x134>
   6fc06:	4c 89 c0             	mov    rax,r8
   6fc09:	4c 29 f8             	sub    rax,r15
   6fc0c:	4c 89 e1             	mov    rcx,r12
   6fc0f:	4c 29 e9             	sub    rcx,r13
   6fc12:	41 be 00 00 00 00    	mov    r14d,0x0
   6fc18:	4c 0f 43 f1          	cmovae r14,rcx
   6fc1c:	4c 39 f0             	cmp    rax,r14
   6fc1f:	4c 0f 42 f0          	cmovb  r14,rax
   6fc23:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6fc2a:	76 75                	jbe    6fca1 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x131>
   6fc2c:	49 83 e6 c0          	and    r14,0xffffffffffffffc0
   6fc30:	4d 01 fe             	add    r14,r15
   6fc33:	4d 39 f7             	cmp    r15,r14
   6fc36:	73 b8                	jae    6fbf0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x80>
   6fc38:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6fc3f:	00 
   6fc40:	4c 89 f8             	mov    rax,r15
   6fc43:	48 c1 e8 03          	shr    rax,0x3
   6fc47:	4c 8b 1c 07          	mov    r11,QWORD PTR [rdi+rax*1]
   6fc4b:	31 c0                	xor    eax,eax
   6fc4d:	f3 49 0f b8 c3       	popcnt rax,r11
   6fc52:	44 89 e9             	mov    ecx,r13d
   6fc55:	4c 01 e8             	add    rax,r13
   6fc58:	49 c1 ed 03          	shr    r13,0x3
   6fc5c:	4e 8b 14 2a          	mov    r10,QWORD PTR [rdx+r13*1]
   6fc60:	46 0f b6 6c 2a 08    	movzx  r13d,BYTE PTR [rdx+r13*1+0x8]
   6fc66:	80 e1 07             	and    cl,0x7
   6fc69:	4d 0f ad ea          	shrd   r10,r13,cl
   6fc6d:	c4 c1 fb 92 ca       	kmovq  k1,r10
   6fc72:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fc78:	c4 c1 fb 92 cb       	kmovq  k1,r11
   6fc7d:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6fc83:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6fc89:	62 b1 fe 48 7f 24 3b 	vmovdqu64 ZMMWORD PTR [rbx+r15*1],zmm4
   6fc90:	49 83 c7 40          	add    r15,0x40
   6fc94:	49 89 c5             	mov    r13,rax
   6fc97:	4d 39 f7             	cmp    r15,r14
   6fc9a:	72 a4                	jb     6fc40 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0xd0>
   6fc9c:	e9 52 ff ff ff       	jmp    6fbf3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x83>
   6fca1:	4c 89 e8             	mov    rax,r13
   6fca4:	49 8d 4f 40          	lea    rcx,[r15+0x40]
   6fca8:	4c 39 c1             	cmp    rcx,r8
   6fcab:	76 15                	jbe    6fcc2 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x152>
   6fcad:	4d 89 fc             	mov    r12,r15
   6fcb0:	44 8b 6d d4          	mov    r13d,DWORD PTR [rbp-0x2c]
   6fcb4:	4d 39 c4             	cmp    r12,r8
   6fcb7:	0f 82 91 00 00 00    	jb     6fd4e <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1de>
   6fcbd:	e9 07 01 00 00       	jmp    6fdc9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x259>
   6fcc2:	44 8b 6d d4          	mov    r13d,DWORD PTR [rbp-0x2c]
   6fcc6:	66 2e 0f 1f 84 00 00 	cs nop WORD PTR [rax+rax*1+0x0]
   6fccd:	00 00 00 
   6fcd0:	48 89 c1             	mov    rcx,rax
   6fcd3:	48 c1 e9 03          	shr    rcx,0x3
   6fcd7:	4c 8d 51 09          	lea    r10,[rcx+0x9]
   6fcdb:	4d 39 ca             	cmp    r10,r9
   6fcde:	77 66                	ja     6fd46 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1d6>
   6fce0:	4d 89 fa             	mov    r10,r15
   6fce3:	49 c1 ea 03          	shr    r10,0x3
   6fce7:	4e 8b 14 17          	mov    r10,QWORD PTR [rdi+r10*1]
   6fceb:	45 31 db             	xor    r11d,r11d
   6fcee:	f3 4d 0f b8 da       	popcnt r11,r10
   6fcf3:	4c 8b 34 0a          	mov    r14,QWORD PTR [rdx+rcx*1]
   6fcf7:	44 0f b6 64 0a 08    	movzx  r12d,BYTE PTR [rdx+rcx*1+0x8]
   6fcfd:	89 c1                	mov    ecx,eax
   6fcff:	80 e1 07             	and    cl,0x7
   6fd02:	4d 0f ad e6          	shrd   r14,r12,cl
   6fd06:	c4 c1 fb 92 ce       	kmovq  k1,r14
   6fd0b:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fd11:	c4 c1 fb 92 ca       	kmovq  k1,r10
   6fd16:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6fd1c:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6fd22:	62 b1 fe 48 7f 24 3b 	vmovdqu64 ZMMWORD PTR [rbx+r15*1],zmm4
   6fd29:	4c 01 d8             	add    rax,r11
   6fd2c:	4d 8d 67 40          	lea    r12,[r15+0x40]
   6fd30:	49 83 ef 80          	sub    r15,0xffffffffffffff80
   6fd34:	4d 39 c7             	cmp    r15,r8
   6fd37:	4d 89 e7             	mov    r15,r12
   6fd3a:	76 94                	jbe    6fcd0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x160>
   6fd3c:	4d 39 c4             	cmp    r12,r8
   6fd3f:	72 0d                	jb     6fd4e <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1de>
   6fd41:	e9 83 00 00 00       	jmp    6fdc9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x259>
   6fd46:	4d 89 fc             	mov    r12,r15
   6fd49:	4d 39 c4             	cmp    r12,r8
   6fd4c:	73 7b                	jae    6fdc9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x259>
   6fd4e:	0f b6 4d 10          	movzx  ecx,BYTE PTR [rbp+0x10]
   6fd52:	44 0f b6 f1          	movzx  r14d,cl
   6fd56:	0f b6 4d 18          	movzx  ecx,BYTE PTR [rbp+0x18]
   6fd5a:	44 0f b6 f9          	movzx  r15d,cl
   6fd5e:	eb 0f                	jmp    6fd6f <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1ff>
   6fd60:	44 89 e9             	mov    ecx,r13d
   6fd63:	42 88 0c 23          	mov    BYTE PTR [rbx+r12*1],cl
   6fd67:	49 ff c4             	inc    r12
   6fd6a:	4d 39 e0             	cmp    r8,r12
   6fd6d:	74 5a                	je     6fdc9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x259>
   6fd6f:	4c 89 e1             	mov    rcx,r12
   6fd72:	48 c1 e9 03          	shr    rcx,0x3
   6fd76:	48 39 f1             	cmp    rcx,rsi
   6fd79:	73 6c                	jae    6fde7 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x277>
   6fd7b:	0f b6 0c 0f          	movzx  ecx,BYTE PTR [rdi+rcx*1]
   6fd7f:	45 89 e2             	mov    r10d,r12d
   6fd82:	41 83 e2 07          	and    r10d,0x7
   6fd86:	44 0f a3 d1          	bt     ecx,r10d
   6fd8a:	73 d4                	jae    6fd60 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1f0>
   6fd8c:	48 89 c1             	mov    rcx,rax
   6fd8f:	48 c1 e9 03          	shr    rcx,0x3
   6fd93:	4c 39 c9             	cmp    rcx,r9
   6fd96:	73 28                	jae    6fdc0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x250>
   6fd98:	4c 8d 50 01          	lea    r10,[rax+0x1]
   6fd9c:	0f b6 0c 0a          	movzx  ecx,BYTE PTR [rdx+rcx*1]
   6fda0:	83 e0 07             	and    eax,0x7
   6fda3:	0f a3 c1             	bt     ecx,eax
   6fda6:	44 89 f9             	mov    ecx,r15d
   6fda9:	41 0f 43 ce          	cmovae ecx,r14d
   6fdad:	4c 89 d0             	mov    rax,r10
   6fdb0:	eb b1                	jmp    6fd63 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1f3>
   6fdb2:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fdb9:	1f 84 00 00 00 00 00 
   6fdc0:	48 ff c0             	inc    rax
   6fdc3:	0f b6 4d 10          	movzx  ecx,BYTE PTR [rbp+0x10]
   6fdc7:	eb 9a                	jmp    6fd63 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1f3>
   6fdc9:	48 83 c4 08          	add    rsp,0x8
   6fdcd:	5b                   	pop    rbx
   6fdce:	41 5c                	pop    r12
   6fdd0:	41 5d                	pop    r13
   6fdd2:	41 5e                	pop    r14
   6fdd4:	41 5f                	pop    r15
   6fdd6:	5d                   	pop    rbp
   6fdd7:	c5 f8 77             	vzeroupper
   6fdda:	c3                   	ret
   6fddb:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   6fde2:	e9 be fd ff ff       	jmp    6fba5 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x35>
   6fde7:	48 8d 15 82 b1 08 00 	lea    rdx,[rip+0x8b182]        # faf70 <anon.9c2fa047014653a4dd4e8b50de0884b6.147.llvm.6066976443177580866+0x278>
   6fdee:	48 89 cf             	mov    rdi,rcx
   6fdf1:	c5 f8 77             	vzeroupper
   6fdf4:	ff 15 a6 0e 09 00    	call   QWORD PTR [rip+0x90ea6]        # 100ca0 <_DYNAMIC+0x270>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:


target/x86-prs/bin/probe-leaf-expand-v65-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fe00 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_>:
   6fe00:	55                   	push   rbp
   6fe01:	48 89 e5             	mov    rbp,rsp
   6fe04:	41 57                	push   r15
   6fe06:	41 56                	push   r14
   6fe08:	41 55                	push   r13
   6fe0a:	41 54                	push   r12
   6fe0c:	53                   	push   rbx
   6fe0d:	50                   	push   rax
   6fe0e:	44 0f b6 5d 18       	movzx  r11d,BYTE PTR [rbp+0x18]
   6fe13:	45 31 e4             	xor    r12d,r12d
   6fe16:	49 89 ca             	mov    r10,rcx
   6fe19:	48 89 c8             	mov    rax,rcx
   6fe1c:	48 83 e8 08          	sub    rax,0x8
   6fe20:	4c 0f 43 e0          	cmovae r12,rax
   6fe24:	4c 89 e0             	mov    rax,r12
   6fe27:	48 c1 e8 3d          	shr    rax,0x3d
   6fe2b:	0f 85 2c 02 00 00    	jne    7005d <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x25d>
   6fe31:	49 c1 e4 03          	shl    r12,0x3
   6fe35:	48 8b 5d 20          	mov    rbx,QWORD PTR [rbp+0x20]
   6fe39:	44 89 4d d4          	mov    DWORD PTR [rbp-0x2c],r9d
   6fe3d:	62 d2 7d 48 7a c1    	vpbroadcastb zmm0,r9d
   6fe43:	0f b6 45 10          	movzx  eax,BYTE PTR [rbp+0x10]
   6fe47:	62 f2 7d 48 7a c8    	vpbroadcastb zmm1,eax
   6fe4d:	62 d2 7d 48 7a d3    	vpbroadcastb zmm2,r11d
   6fe53:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   6fe5a:	73 0d                	jae    6fe69 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x69>
   6fe5c:	45 31 ff             	xor    r15d,r15d
   6fe5f:	31 c0                	xor    eax,eax
   6fe61:	4d 89 d1             	mov    r9,r10
   6fe64:	e9 ce 00 00 00       	jmp    6ff37 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x137>
   6fe69:	45 31 ed             	xor    r13d,r13d
   6fe6c:	45 31 ff             	xor    r15d,r15d
   6fe6f:	4d 89 d1             	mov    r9,r10
   6fe72:	eb 22                	jmp    6fe96 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x96>
   6fe74:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fe7b:	00 00 00 00 00 
   6fe80:	4c 89 e8             	mov    rax,r13
   6fe83:	49 8d 8f 00 01 00 00 	lea    rcx,[r15+0x100]
   6fe8a:	49 89 c5             	mov    r13,rax
   6fe8d:	4c 39 c1             	cmp    rcx,r8
   6fe90:	0f 87 a1 00 00 00    	ja     6ff37 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x137>
   6fe96:	4c 89 c0             	mov    rax,r8
   6fe99:	4c 29 f8             	sub    rax,r15
   6fe9c:	4c 89 e1             	mov    rcx,r12
   6fe9f:	4c 29 e9             	sub    rcx,r13
   6fea2:	41 be 00 00 00 00    	mov    r14d,0x0
   6fea8:	4c 0f 43 f1          	cmovae r14,rcx
   6feac:	4c 39 f0             	cmp    rax,r14
   6feaf:	4c 0f 42 f0          	cmovb  r14,rax
   6feb3:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6feba:	76 78                	jbe    6ff34 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x134>
   6febc:	49 83 e6 c0          	and    r14,0xffffffffffffffc0
   6fec0:	4d 01 fe             	add    r14,r15
   6fec3:	4d 39 f7             	cmp    r15,r14
   6fec6:	73 b8                	jae    6fe80 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x80>
   6fec8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6fecf:	00 
   6fed0:	4c 89 f8             	mov    rax,r15
   6fed3:	48 c1 e8 03          	shr    rax,0x3
   6fed7:	4c 8b 1c 07          	mov    r11,QWORD PTR [rdi+rax*1]
   6fedb:	49 f7 d3             	not    r11
   6fede:	31 c0                	xor    eax,eax
   6fee0:	f3 49 0f b8 c3       	popcnt rax,r11
   6fee5:	44 89 e9             	mov    ecx,r13d
   6fee8:	4c 01 e8             	add    rax,r13
   6feeb:	49 c1 ed 03          	shr    r13,0x3
   6feef:	4e 8b 14 2a          	mov    r10,QWORD PTR [rdx+r13*1]
   6fef3:	46 0f b6 6c 2a 08    	movzx  r13d,BYTE PTR [rdx+r13*1+0x8]
   6fef9:	80 e1 07             	and    cl,0x7
   6fefc:	4d 0f ad ea          	shrd   r10,r13,cl
   6ff00:	c4 c1 fb 92 ca       	kmovq  k1,r10
   6ff05:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ff0b:	c4 c1 fb 92 cb       	kmovq  k1,r11
   6ff10:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6ff16:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6ff1c:	62 b1 fe 48 7f 24 3b 	vmovdqu64 ZMMWORD PTR [rbx+r15*1],zmm4
   6ff23:	49 83 c7 40          	add    r15,0x40
   6ff27:	49 89 c5             	mov    r13,rax
   6ff2a:	4d 39 f7             	cmp    r15,r14
   6ff2d:	72 a1                	jb     6fed0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0xd0>
   6ff2f:	e9 4f ff ff ff       	jmp    6fe83 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x83>
   6ff34:	4c 89 e8             	mov    rax,r13
   6ff37:	49 8d 4f 40          	lea    rcx,[r15+0x40]
   6ff3b:	4c 39 c1             	cmp    rcx,r8
   6ff3e:	76 15                	jbe    6ff55 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x155>
   6ff40:	4d 89 fc             	mov    r12,r15
   6ff43:	44 8b 6d d4          	mov    r13d,DWORD PTR [rbp-0x2c]
   6ff47:	4d 39 c4             	cmp    r12,r8
   6ff4a:	0f 82 8e 00 00 00    	jb     6ffde <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1de>
   6ff50:	e9 f6 00 00 00       	jmp    7004b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x24b>
   6ff55:	44 8b 6d d4          	mov    r13d,DWORD PTR [rbp-0x2c]
   6ff59:	0f 1f 80 00 00 00 00 	nop    DWORD PTR [rax+0x0]
   6ff60:	48 89 c1             	mov    rcx,rax
   6ff63:	48 c1 e9 03          	shr    rcx,0x3
   6ff67:	4c 8d 51 09          	lea    r10,[rcx+0x9]
   6ff6b:	4d 39 ca             	cmp    r10,r9
   6ff6e:	77 66                	ja     6ffd6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1d6>
   6ff70:	4d 89 fa             	mov    r10,r15
   6ff73:	49 c1 ea 03          	shr    r10,0x3
   6ff77:	4e 8b 14 17          	mov    r10,QWORD PTR [rdi+r10*1]
   6ff7b:	49 f7 d2             	not    r10
   6ff7e:	45 31 db             	xor    r11d,r11d
   6ff81:	f3 4d 0f b8 da       	popcnt r11,r10
   6ff86:	4c 8b 34 0a          	mov    r14,QWORD PTR [rdx+rcx*1]
   6ff8a:	44 0f b6 64 0a 08    	movzx  r12d,BYTE PTR [rdx+rcx*1+0x8]
   6ff90:	89 c1                	mov    ecx,eax
   6ff92:	80 e1 07             	and    cl,0x7
   6ff95:	4d 0f ad e6          	shrd   r14,r12,cl
   6ff99:	c4 c1 fb 92 ce       	kmovq  k1,r14
   6ff9e:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ffa4:	c4 c1 fb 92 ca       	kmovq  k1,r10
   6ffa9:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6ffaf:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6ffb5:	62 b1 fe 48 7f 24 3b 	vmovdqu64 ZMMWORD PTR [rbx+r15*1],zmm4
   6ffbc:	4c 01 d8             	add    rax,r11
   6ffbf:	4d 8d 67 40          	lea    r12,[r15+0x40]
   6ffc3:	49 83 ef 80          	sub    r15,0xffffffffffffff80
   6ffc7:	4d 39 c7             	cmp    r15,r8
   6ffca:	4d 89 e7             	mov    r15,r12
   6ffcd:	76 91                	jbe    6ff60 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x160>
   6ffcf:	4d 39 c4             	cmp    r12,r8
   6ffd2:	72 0a                	jb     6ffde <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1de>
   6ffd4:	eb 75                	jmp    7004b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x24b>
   6ffd6:	4d 89 fc             	mov    r12,r15
   6ffd9:	4d 39 c4             	cmp    r12,r8
   6ffdc:	73 6d                	jae    7004b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x24b>
   6ffde:	0f b6 4d 10          	movzx  ecx,BYTE PTR [rbp+0x10]
   6ffe2:	44 0f b6 f1          	movzx  r14d,cl
   6ffe6:	0f b6 4d 18          	movzx  ecx,BYTE PTR [rbp+0x18]
   6ffea:	44 0f b6 f9          	movzx  r15d,cl
   6ffee:	eb 0f                	jmp    6ffff <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1ff>
   6fff0:	44 89 e9             	mov    ecx,r13d
   6fff3:	42 88 0c 23          	mov    BYTE PTR [rbx+r12*1],cl
   6fff7:	49 ff c4             	inc    r12
   6fffa:	4d 39 e0             	cmp    r8,r12
   6fffd:	74 4c                	je     7004b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x24b>
   6ffff:	4c 89 e1             	mov    rcx,r12
   70002:	48 c1 e9 03          	shr    rcx,0x3
   70006:	48 39 f1             	cmp    rcx,rsi
   70009:	73 5e                	jae    70069 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x269>
   7000b:	0f b6 0c 0f          	movzx  ecx,BYTE PTR [rdi+rcx*1]
   7000f:	45 89 e2             	mov    r10d,r12d
   70012:	41 83 e2 07          	and    r10d,0x7
   70016:	44 0f a3 d1          	bt     ecx,r10d
   7001a:	72 d4                	jb     6fff0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1f0>
   7001c:	48 89 c1             	mov    rcx,rax
   7001f:	48 c1 e9 03          	shr    rcx,0x3
   70023:	4c 39 c9             	cmp    rcx,r9
   70026:	73 1a                	jae    70042 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x242>
   70028:	4c 8d 50 01          	lea    r10,[rax+0x1]
   7002c:	0f b6 0c 0a          	movzx  ecx,BYTE PTR [rdx+rcx*1]
   70030:	83 e0 07             	and    eax,0x7
   70033:	0f a3 c1             	bt     ecx,eax
   70036:	44 89 f9             	mov    ecx,r15d
   70039:	41 0f 43 ce          	cmovae ecx,r14d
   7003d:	4c 89 d0             	mov    rax,r10
   70040:	eb b1                	jmp    6fff3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1f3>
   70042:	48 ff c0             	inc    rax
   70045:	0f b6 4d 10          	movzx  ecx,BYTE PTR [rbp+0x10]
   70049:	eb a8                	jmp    6fff3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1f3>
   7004b:	48 83 c4 08          	add    rsp,0x8
   7004f:	5b                   	pop    rbx
   70050:	41 5c                	pop    r12
   70052:	41 5d                	pop    r13
   70054:	41 5e                	pop    r14
   70056:	41 5f                	pop    r15
   70058:	5d                   	pop    rbp
   70059:	c5 f8 77             	vzeroupper
   7005c:	c3                   	ret
   7005d:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   70064:	e9 cc fd ff ff       	jmp    6fe35 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x35>
   70069:	48 8d 15 00 af 08 00 	lea    rdx,[rip+0x8af00]        # faf70 <anon.9c2fa047014653a4dd4e8b50de0884b6.147.llvm.6066976443177580866+0x278>
   70070:	48 89 cf             	mov    rdi,rcx
   70073:	c5 f8 77             	vzeroupper
   70076:	ff 15 24 0c 09 00    	call   QWORD PTR [rip+0x90c24]        # 100ca0 <_DYNAMIC+0x270>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
