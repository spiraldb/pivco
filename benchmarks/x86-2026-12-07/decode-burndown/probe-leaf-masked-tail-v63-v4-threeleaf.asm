
target/x86-prs/bin/probe-leaf-masked-tail-v63-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fb70 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_>:
   6fb70:	48 89 ce             	mov    rsi,rcx
   6fb73:	45 31 db             	xor    r11d,r11d
   6fb76:	48 89 c8             	mov    rax,rcx
   6fb79:	48 83 e8 08          	sub    rax,0x8
   6fb7d:	4c 0f 43 d8          	cmovae r11,rax
   6fb81:	4c 89 d8             	mov    rax,r11
   6fb84:	48 c1 e8 3d          	shr    rax,0x3d
   6fb88:	0f 85 79 02 00 00    	jne    6fe07 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x297>
   6fb8e:	49 c1 e3 03          	shl    r11,0x3
   6fb92:	55                   	push   rbp
   6fb93:	48 89 e5             	mov    rbp,rsp
   6fb96:	41 57                	push   r15
   6fb98:	41 56                	push   r14
   6fb9a:	41 55                	push   r13
   6fb9c:	41 54                	push   r12
   6fb9e:	53                   	push   rbx
   6fb9f:	4c 8b 55 20          	mov    r10,QWORD PTR [rbp+0x20]
   6fba3:	62 d2 7d 48 7a c1    	vpbroadcastb zmm0,r9d
   6fba9:	62 f2 7d 48 78 4d 10 	vpbroadcastb zmm1,BYTE PTR [rbp+0x10]
   6fbb0:	62 f2 7d 48 78 55 18 	vpbroadcastb zmm2,BYTE PTR [rbp+0x18]
   6fbb7:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   6fbbe:	73 0a                	jae    6fbca <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x5a>
   6fbc0:	31 c0                	xor    eax,eax
   6fbc2:	45 31 c9             	xor    r9d,r9d
   6fbc5:	e9 b8 00 00 00       	jmp    6fc82 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x112>
   6fbca:	31 db                	xor    ebx,ebx
   6fbcc:	31 c0                	xor    eax,eax
   6fbce:	eb 16                	jmp    6fbe6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x76>
   6fbd0:	49 89 d9             	mov    r9,rbx
   6fbd3:	48 8d 88 00 01 00 00 	lea    rcx,[rax+0x100]
   6fbda:	4c 89 cb             	mov    rbx,r9
   6fbdd:	4c 39 c1             	cmp    rcx,r8
   6fbe0:	0f 87 9c 00 00 00    	ja     6fc82 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x112>
   6fbe6:	4c 89 c1             	mov    rcx,r8
   6fbe9:	48 29 c1             	sub    rcx,rax
   6fbec:	4d 89 d9             	mov    r9,r11
   6fbef:	49 29 d9             	sub    r9,rbx
   6fbf2:	41 be 00 00 00 00    	mov    r14d,0x0
   6fbf8:	4d 0f 43 f1          	cmovae r14,r9
   6fbfc:	4c 39 f1             	cmp    rcx,r14
   6fbff:	4c 0f 42 f1          	cmovb  r14,rcx
   6fc03:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6fc0a:	76 73                	jbe    6fc7f <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x10f>
   6fc0c:	49 83 e6 c0          	and    r14,0xffffffffffffffc0
   6fc10:	49 01 c6             	add    r14,rax
   6fc13:	4c 39 f0             	cmp    rax,r14
   6fc16:	73 b8                	jae    6fbd0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x60>
   6fc18:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6fc1f:	00 
   6fc20:	48 89 c1             	mov    rcx,rax
   6fc23:	48 c1 e9 03          	shr    rcx,0x3
   6fc27:	4c 8b 3c 0f          	mov    r15,QWORD PTR [rdi+rcx*1]
   6fc2b:	45 31 c9             	xor    r9d,r9d
   6fc2e:	f3 4d 0f b8 cf       	popcnt r9,r15
   6fc33:	89 d9                	mov    ecx,ebx
   6fc35:	49 01 d9             	add    r9,rbx
   6fc38:	48 c1 eb 03          	shr    rbx,0x3
   6fc3c:	4c 8b 24 1a          	mov    r12,QWORD PTR [rdx+rbx*1]
   6fc40:	0f b6 5c 1a 08       	movzx  ebx,BYTE PTR [rdx+rbx*1+0x8]
   6fc45:	80 e1 07             	and    cl,0x7
   6fc48:	49 0f ad dc          	shrd   r12,rbx,cl
   6fc4c:	c4 c2 9b f5 cf       	pdep   rcx,r12,r15
   6fc51:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6fc56:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fc5c:	c4 c1 fb 92 cf       	kmovq  k1,r15
   6fc61:	62 f2 7d 49 66 db    	vpblendmb zmm3{k1},zmm0,zmm3
   6fc67:	62 d1 fe 48 7f 1c 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm3
   6fc6e:	48 83 c0 40          	add    rax,0x40
   6fc72:	4c 89 cb             	mov    rbx,r9
   6fc75:	4c 39 f0             	cmp    rax,r14
   6fc78:	72 a6                	jb     6fc20 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0xb0>
   6fc7a:	e9 54 ff ff ff       	jmp    6fbd3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x63>
   6fc7f:	49 89 d9             	mov    r9,rbx
   6fc82:	48 8d 48 40          	lea    rcx,[rax+0x40]
   6fc86:	4c 39 c1             	cmp    rcx,r8
   6fc89:	76 05                	jbe    6fc90 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x120>
   6fc8b:	49 89 c3             	mov    r11,rax
   6fc8e:	eb 6c                	jmp    6fcfc <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x18c>
   6fc90:	4c 89 c9             	mov    rcx,r9
   6fc93:	48 c1 e9 03          	shr    rcx,0x3
   6fc97:	4c 8d 59 09          	lea    r11,[rcx+0x9]
   6fc9b:	49 39 f3             	cmp    r11,rsi
   6fc9e:	77 eb                	ja     6fc8b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x11b>
   6fca0:	49 89 c3             	mov    r11,rax
   6fca3:	48 8b 1c 0a          	mov    rbx,QWORD PTR [rdx+rcx*1]
   6fca7:	44 0f b6 74 0a 08    	movzx  r14d,BYTE PTR [rdx+rcx*1+0x8]
   6fcad:	44 89 c9             	mov    ecx,r9d
   6fcb0:	80 e1 07             	and    cl,0x7
   6fcb3:	4c 0f ad f3          	shrd   rbx,r14,cl
   6fcb7:	49 c1 eb 03          	shr    r11,0x3
   6fcbb:	4a 8b 0c 1f          	mov    rcx,QWORD PTR [rdi+r11*1]
   6fcbf:	45 31 db             	xor    r11d,r11d
   6fcc2:	f3 4c 0f b8 d9       	popcnt r11,rcx
   6fcc7:	c4 e2 e3 f5 d9       	pdep   rbx,rbx,rcx
   6fccc:	c4 e1 fb 92 cb       	kmovq  k1,rbx
   6fcd1:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fcd7:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6fcdc:	62 f2 7d 49 66 db    	vpblendmb zmm3{k1},zmm0,zmm3
   6fce2:	62 d1 fe 48 7f 1c 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm3
   6fce9:	4d 01 d9             	add    r9,r11
   6fcec:	4c 8d 58 40          	lea    r11,[rax+0x40]
   6fcf0:	48 83 e8 80          	sub    rax,0xffffffffffffff80
   6fcf4:	4c 39 c0             	cmp    rax,r8
   6fcf7:	4c 89 d8             	mov    rax,r11
   6fcfa:	76 94                	jbe    6fc90 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x120>
   6fcfc:	4c 89 c3             	mov    rbx,r8
   6fcff:	4c 29 db             	sub    rbx,r11
   6fd02:	0f 86 ee 00 00 00    	jbe    6fdf6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x286>
   6fd08:	41 bf 09 00 00 00    	mov    r15d,0x9
   6fd0e:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   6fd15:	e9 9c 00 00 00       	jmp    6fdb6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x246>
   6fd1a:	66 0f 1f 44 00 00    	nop    WORD PTR [rax+rax*1+0x0]
   6fd20:	4c 89 d8             	mov    rax,r11
   6fd23:	48 c1 e8 03          	shr    rax,0x3
   6fd27:	48 8b 04 07          	mov    rax,QWORD PTR [rdi+rax*1]
   6fd2b:	c4 e1 fc 46 c8       	kxnorq k1,k0,k0
   6fd30:	4c 89 c9             	mov    rcx,r9
   6fd33:	48 c1 e9 03          	shr    rcx,0x3
   6fd37:	49 89 f5             	mov    r13,rsi
   6fd3a:	49 29 cd             	sub    r13,rcx
   6fd3d:	41 be 00 00 00 00    	mov    r14d,0x0
   6fd43:	4d 0f 42 ee          	cmovb  r13,r14
   6fd47:	49 83 fd 09          	cmp    r13,0x9
   6fd4b:	4d 0f 43 ef          	cmovae r13,r15
   6fd4f:	c4 42 90 f5 ec       	bzhi   r13,r12,r13
   6fd54:	48 39 f1             	cmp    rcx,rsi
   6fd57:	48 0f 43 ce          	cmovae rcx,rsi
   6fd5b:	c4 c1 7b 92 d5       	kmovd  k2,r13d
   6fd60:	62 f1 7f 8a 6f 1c 0a 	vmovdqu8 xmm3{k2}{z},XMMWORD PTR [rdx+rcx*1]
   6fd67:	c4 c1 f9 7e dd       	vmovq  r13,xmm3
   6fd6c:	c4 c3 f9 16 de 01    	vpextrq r14,xmm3,0x1
   6fd72:	44 89 c9             	mov    ecx,r9d
   6fd75:	80 e1 07             	and    cl,0x7
   6fd78:	4d 0f ad f5          	shrd   r13,r14,cl
   6fd7c:	c4 e2 93 f5 c8       	pdep   rcx,r13,rax
   6fd81:	c4 e1 fb 92 d1       	kmovq  k2,rcx
   6fd86:	62 f2 75 4a 66 da    	vpblendmb zmm3{k2},zmm1,zmm2
   6fd8c:	c4 e1 fb 92 d0       	kmovq  k2,rax
   6fd91:	62 f2 7d 4a 66 db    	vpblendmb zmm3{k2},zmm0,zmm3
   6fd97:	62 91 7f 49 7f 1c 1a 	vmovdqu8 ZMMWORD PTR [r10+r11*1]{k1},zmm3
   6fd9e:	f3 48 0f b8 c0       	popcnt rax,rax
   6fda3:	4c 01 c8             	add    rax,r9
   6fda6:	49 83 c3 40          	add    r11,0x40
   6fdaa:	48 83 c3 c0          	add    rbx,0xffffffffffffffc0
   6fdae:	49 89 c1             	mov    r9,rax
   6fdb1:	4d 39 c3             	cmp    r11,r8
   6fdb4:	73 43                	jae    6fdf9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x289>
   6fdb6:	48 83 fb 3f          	cmp    rbx,0x3f
   6fdba:	0f 87 60 ff ff ff    	ja     6fd20 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1b0>
   6fdc0:	48 8d 43 07          	lea    rax,[rbx+0x7]
   6fdc4:	48 c1 e8 03          	shr    rax,0x3
   6fdc8:	c4 c2 f8 f5 c4       	bzhi   rax,r12,rax
   6fdcd:	4c 89 d9             	mov    rcx,r11
   6fdd0:	48 c1 e9 03          	shr    rcx,0x3
   6fdd4:	c5 fb 92 c8          	kmovd  k1,eax
   6fdd8:	62 f1 7f 89 6f 1c 0f 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdi+rcx*1]
   6fddf:	c4 e1 f9 7e d8       	vmovq  rax,xmm3
   6fde4:	c4 c2 e0 f5 cc       	bzhi   rcx,r12,rbx
   6fde9:	48 21 c8             	and    rax,rcx
   6fdec:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6fdf1:	e9 3a ff ff ff       	jmp    6fd30 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1c0>
   6fdf6:	4c 89 c8             	mov    rax,r9
   6fdf9:	5b                   	pop    rbx
   6fdfa:	41 5c                	pop    r12
   6fdfc:	41 5d                	pop    r13
   6fdfe:	41 5e                	pop    r14
   6fe00:	41 5f                	pop    r15
   6fe02:	5d                   	pop    rbp
   6fe03:	c5 f8 77             	vzeroupper
   6fe06:	c3                   	ret
   6fe07:	49 c7 c3 ff ff ff ff 	mov    r11,0xffffffffffffffff
   6fe0e:	e9 7f fd ff ff       	jmp    6fb92 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x22>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:


target/x86-prs/bin/probe-leaf-masked-tail-v63-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fe20 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_>:
   6fe20:	55                   	push   rbp
   6fe21:	48 89 e5             	mov    rbp,rsp
   6fe24:	41 57                	push   r15
   6fe26:	41 56                	push   r14
   6fe28:	41 55                	push   r13
   6fe2a:	41 54                	push   r12
   6fe2c:	53                   	push   rbx
   6fe2d:	45 31 db             	xor    r11d,r11d
   6fe30:	48 89 4d d0          	mov    QWORD PTR [rbp-0x30],rcx
   6fe34:	48 89 c8             	mov    rax,rcx
   6fe37:	48 83 e8 08          	sub    rax,0x8
   6fe3b:	4c 0f 43 d8          	cmovae r11,rax
   6fe3f:	4c 89 d8             	mov    rax,r11
   6fe42:	48 c1 e8 3d          	shr    rax,0x3d
   6fe46:	0f 85 9d 02 00 00    	jne    700e9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2c9>
   6fe4c:	49 c1 e3 03          	shl    r11,0x3
   6fe50:	4c 8b 55 20          	mov    r10,QWORD PTR [rbp+0x20]
   6fe54:	62 d2 7d 48 7a c1    	vpbroadcastb zmm0,r9d
   6fe5a:	62 f2 7d 48 78 4d 10 	vpbroadcastb zmm1,BYTE PTR [rbp+0x10]
   6fe61:	62 f2 7d 48 78 55 18 	vpbroadcastb zmm2,BYTE PTR [rbp+0x18]
   6fe68:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   6fe6f:	73 0a                	jae    6fe7b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x5b>
   6fe71:	31 c0                	xor    eax,eax
   6fe73:	45 31 c9             	xor    r9d,r9d
   6fe76:	e9 ca 00 00 00       	jmp    6ff45 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x125>
   6fe7b:	31 db                	xor    ebx,ebx
   6fe7d:	31 c0                	xor    eax,eax
   6fe7f:	eb 25                	jmp    6fea6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x86>
   6fe81:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fe88:	0f 1f 84 00 00 00 00 
   6fe8f:	00 
   6fe90:	49 89 d9             	mov    r9,rbx
   6fe93:	48 8d 88 00 01 00 00 	lea    rcx,[rax+0x100]
   6fe9a:	4c 89 cb             	mov    rbx,r9
   6fe9d:	4c 39 c1             	cmp    rcx,r8
   6fea0:	0f 87 9f 00 00 00    	ja     6ff45 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x125>
   6fea6:	4c 89 c1             	mov    rcx,r8
   6fea9:	48 29 c1             	sub    rcx,rax
   6feac:	4d 89 d9             	mov    r9,r11
   6feaf:	49 29 d9             	sub    r9,rbx
   6feb2:	41 be 00 00 00 00    	mov    r14d,0x0
   6feb8:	4d 0f 43 f1          	cmovae r14,r9
   6febc:	4c 39 f1             	cmp    rcx,r14
   6febf:	4c 0f 42 f1          	cmovb  r14,rcx
   6fec3:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6feca:	76 76                	jbe    6ff42 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x122>
   6fecc:	49 83 e6 c0          	and    r14,0xffffffffffffffc0
   6fed0:	49 01 c6             	add    r14,rax
   6fed3:	4c 39 f0             	cmp    rax,r14
   6fed6:	73 b8                	jae    6fe90 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x70>
   6fed8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6fedf:	00 
   6fee0:	48 89 c1             	mov    rcx,rax
   6fee3:	48 c1 e9 03          	shr    rcx,0x3
   6fee7:	4c 8b 3c 0f          	mov    r15,QWORD PTR [rdi+rcx*1]
   6feeb:	49 f7 d7             	not    r15
   6feee:	45 31 c9             	xor    r9d,r9d
   6fef1:	f3 4d 0f b8 cf       	popcnt r9,r15
   6fef6:	89 d9                	mov    ecx,ebx
   6fef8:	49 01 d9             	add    r9,rbx
   6fefb:	48 c1 eb 03          	shr    rbx,0x3
   6feff:	4c 8b 24 1a          	mov    r12,QWORD PTR [rdx+rbx*1]
   6ff03:	0f b6 5c 1a 08       	movzx  ebx,BYTE PTR [rdx+rbx*1+0x8]
   6ff08:	80 e1 07             	and    cl,0x7
   6ff0b:	49 0f ad dc          	shrd   r12,rbx,cl
   6ff0f:	c4 c2 9b f5 cf       	pdep   rcx,r12,r15
   6ff14:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6ff19:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ff1f:	c4 c1 fb 92 cf       	kmovq  k1,r15
   6ff24:	62 f2 7d 49 66 db    	vpblendmb zmm3{k1},zmm0,zmm3
   6ff2a:	62 d1 fe 48 7f 1c 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm3
   6ff31:	48 83 c0 40          	add    rax,0x40
   6ff35:	4c 89 cb             	mov    rbx,r9
   6ff38:	4c 39 f0             	cmp    rax,r14
   6ff3b:	72 a3                	jb     6fee0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0xc0>
   6ff3d:	e9 51 ff ff ff       	jmp    6fe93 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x73>
   6ff42:	49 89 d9             	mov    r9,rbx
   6ff45:	48 8d 48 40          	lea    rcx,[rax+0x40]
   6ff49:	4c 39 c1             	cmp    rcx,r8
   6ff4c:	76 12                	jbe    6ff60 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x140>
   6ff4e:	49 89 c3             	mov    r11,rax
   6ff51:	eb 7d                	jmp    6ffd0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1b0>
   6ff53:	66 66 66 66 2e 0f 1f 	data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6ff5a:	84 00 00 00 00 00 
   6ff60:	4c 89 c9             	mov    rcx,r9
   6ff63:	48 c1 e9 03          	shr    rcx,0x3
   6ff67:	4c 8d 59 09          	lea    r11,[rcx+0x9]
   6ff6b:	4c 3b 5d d0          	cmp    r11,QWORD PTR [rbp-0x30]
   6ff6f:	77 dd                	ja     6ff4e <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x12e>
   6ff71:	49 89 c3             	mov    r11,rax
   6ff74:	49 c1 eb 03          	shr    r11,0x3
   6ff78:	48 8b 1c 0a          	mov    rbx,QWORD PTR [rdx+rcx*1]
   6ff7c:	44 0f b6 74 0a 08    	movzx  r14d,BYTE PTR [rdx+rcx*1+0x8]
   6ff82:	44 89 c9             	mov    ecx,r9d
   6ff85:	80 e1 07             	and    cl,0x7
   6ff88:	4c 0f ad f3          	shrd   rbx,r14,cl
   6ff8c:	4a 8b 0c 1f          	mov    rcx,QWORD PTR [rdi+r11*1]
   6ff90:	48 f7 d1             	not    rcx
   6ff93:	45 31 db             	xor    r11d,r11d
   6ff96:	f3 4c 0f b8 d9       	popcnt r11,rcx
   6ff9b:	c4 e2 e3 f5 d9       	pdep   rbx,rbx,rcx
   6ffa0:	c4 e1 fb 92 cb       	kmovq  k1,rbx
   6ffa5:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ffab:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6ffb0:	62 f2 7d 49 66 db    	vpblendmb zmm3{k1},zmm0,zmm3
   6ffb6:	62 d1 fe 48 7f 1c 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm3
   6ffbd:	4d 01 d9             	add    r9,r11
   6ffc0:	4c 8d 58 40          	lea    r11,[rax+0x40]
   6ffc4:	48 83 e8 80          	sub    rax,0xffffffffffffff80
   6ffc8:	4c 39 c0             	cmp    rax,r8
   6ffcb:	4c 89 d8             	mov    rax,r11
   6ffce:	76 90                	jbe    6ff60 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x140>
   6ffd0:	4c 89 c3             	mov    rbx,r8
   6ffd3:	4c 29 db             	sub    rbx,r11
   6ffd6:	0f 86 fc 00 00 00    	jbe    700d8 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2b8>
   6ffdc:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   6ffe3:	e9 b5 00 00 00       	jmp    7009d <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x27d>
   6ffe8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6ffef:	00 
   6fff0:	4c 89 d8             	mov    rax,r11
   6fff3:	48 c1 e8 03          	shr    rax,0x3
   6fff7:	48 8b 0c 07          	mov    rcx,QWORD PTR [rdi+rax*1]
   6fffb:	48 c7 c0 ff ff ff ff 	mov    rax,0xffffffffffffffff
   70002:	c4 62 f0 f2 e8       	andn   r13,rcx,rax
   70007:	4c 89 c9             	mov    rcx,r9
   7000a:	48 c1 e9 03          	shr    rcx,0x3
   7000e:	4c 8b 75 d0          	mov    r14,QWORD PTR [rbp-0x30]
   70012:	4c 89 f6             	mov    rsi,r14
   70015:	48 29 ce             	sub    rsi,rcx
   70018:	41 bf 00 00 00 00    	mov    r15d,0x0
   7001e:	49 0f 42 f7          	cmovb  rsi,r15
   70022:	48 83 fe 09          	cmp    rsi,0x9
   70026:	41 bf 09 00 00 00    	mov    r15d,0x9
   7002c:	49 0f 43 f7          	cmovae rsi,r15
   70030:	c4 c2 c8 f5 f4       	bzhi   rsi,r12,rsi
   70035:	4c 39 f1             	cmp    rcx,r14
   70038:	49 0f 43 ce          	cmovae rcx,r14
   7003c:	c5 fb 92 ce          	kmovd  k1,esi
   70040:	62 f1 7f 89 6f 1c 0a 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdx+rcx*1]
   70047:	c4 e1 f9 7e de       	vmovq  rsi,xmm3
   7004c:	c4 c3 f9 16 de 01    	vpextrq r14,xmm3,0x1
   70052:	44 89 c9             	mov    ecx,r9d
   70055:	80 e1 07             	and    cl,0x7
   70058:	4c 0f ad f6          	shrd   rsi,r14,cl
   7005c:	c4 c2 cb f5 cd       	pdep   rcx,rsi,r13
   70061:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   70066:	c4 e1 fb 92 d0       	kmovq  k2,rax
   7006b:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   70071:	c4 c1 fb 92 cd       	kmovq  k1,r13
   70076:	62 f2 7d 49 66 db    	vpblendmb zmm3{k1},zmm0,zmm3
   7007c:	62 91 7f 4a 7f 1c 1a 	vmovdqu8 ZMMWORD PTR [r10+r11*1]{k2},zmm3
   70083:	31 c0                	xor    eax,eax
   70085:	f3 49 0f b8 c5       	popcnt rax,r13
   7008a:	4c 01 c8             	add    rax,r9
   7008d:	49 83 c3 40          	add    r11,0x40
   70091:	48 83 c3 c0          	add    rbx,0xffffffffffffffc0
   70095:	49 89 c1             	mov    r9,rax
   70098:	4d 39 c3             	cmp    r11,r8
   7009b:	73 3e                	jae    700db <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2bb>
   7009d:	48 83 fb 3f          	cmp    rbx,0x3f
   700a1:	0f 87 49 ff ff ff    	ja     6fff0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1d0>
   700a7:	48 8d 43 07          	lea    rax,[rbx+0x7]
   700ab:	48 c1 e8 03          	shr    rax,0x3
   700af:	c4 c2 f8 f5 c4       	bzhi   rax,r12,rax
   700b4:	4c 89 d9             	mov    rcx,r11
   700b7:	48 c1 e9 03          	shr    rcx,0x3
   700bb:	c5 fb 92 c8          	kmovd  k1,eax
   700bf:	62 f1 7f 89 6f 1c 0f 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdi+rcx*1]
   700c6:	c4 e1 f9 7e d9       	vmovq  rcx,xmm3
   700cb:	c4 c2 e0 f5 c4       	bzhi   rax,r12,rbx
   700d0:	48 21 c1             	and    rcx,rax
   700d3:	e9 2a ff ff ff       	jmp    70002 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1e2>
   700d8:	4c 89 c8             	mov    rax,r9
   700db:	5b                   	pop    rbx
   700dc:	41 5c                	pop    r12
   700de:	41 5d                	pop    r13
   700e0:	41 5e                	pop    r14
   700e2:	41 5f                	pop    r15
   700e4:	5d                   	pop    rbp
   700e5:	c5 f8 77             	vzeroupper
   700e8:	c3                   	ret
   700e9:	49 c7 c3 ff ff ff ff 	mov    r11,0xffffffffffffffff
   700f0:	e9 5b fd ff ff       	jmp    6fe50 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x30>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
