
target/x86-prs/bin/probe-leaf-expand-tail-v66-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fb70 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_>:
   6fb70:	48 89 ce             	mov    rsi,rcx
   6fb73:	45 31 db             	xor    r11d,r11d
   6fb76:	48 89 c8             	mov    rax,rcx
   6fb79:	48 83 e8 08          	sub    rax,0x8
   6fb7d:	4c 0f 43 d8          	cmovae r11,rax
   6fb81:	4c 89 d8             	mov    rax,r11
   6fb84:	48 c1 e8 3d          	shr    rax,0x3d
   6fb88:	0f 85 8a 02 00 00    	jne    6fe18 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x2a8>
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
   6fbc5:	e9 b9 00 00 00       	jmp    6fc83 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x113>
   6fbca:	31 db                	xor    ebx,ebx
   6fbcc:	31 c0                	xor    eax,eax
   6fbce:	eb 16                	jmp    6fbe6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x76>
   6fbd0:	49 89 d9             	mov    r9,rbx
   6fbd3:	48 8d 88 00 01 00 00 	lea    rcx,[rax+0x100]
   6fbda:	4c 89 cb             	mov    rbx,r9
   6fbdd:	4c 39 c1             	cmp    rcx,r8
   6fbe0:	0f 87 9d 00 00 00    	ja     6fc83 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x113>
   6fbe6:	4c 89 c1             	mov    rcx,r8
   6fbe9:	48 29 c1             	sub    rcx,rax
   6fbec:	4d 89 d9             	mov    r9,r11
   6fbef:	49 29 d9             	sub    r9,rbx
   6fbf2:	41 be 00 00 00 00    	mov    r14d,0x0
   6fbf8:	4d 0f 43 f1          	cmovae r14,r9
   6fbfc:	4c 39 f1             	cmp    rcx,r14
   6fbff:	4c 0f 42 f1          	cmovb  r14,rcx
   6fc03:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6fc0a:	76 74                	jbe    6fc80 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x110>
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
   6fc4c:	c4 c1 fb 92 cc       	kmovq  k1,r12
   6fc51:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fc57:	c4 c1 fb 92 cf       	kmovq  k1,r15
   6fc5c:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6fc62:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6fc68:	62 d1 fe 48 7f 24 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm4
   6fc6f:	48 83 c0 40          	add    rax,0x40
   6fc73:	4c 89 cb             	mov    rbx,r9
   6fc76:	4c 39 f0             	cmp    rax,r14
   6fc79:	72 a5                	jb     6fc20 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0xb0>
   6fc7b:	e9 53 ff ff ff       	jmp    6fbd3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x63>
   6fc80:	49 89 d9             	mov    r9,rbx
   6fc83:	48 8d 48 40          	lea    rcx,[rax+0x40]
   6fc87:	4c 39 c1             	cmp    rcx,r8
   6fc8a:	76 14                	jbe    6fca0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x130>
   6fc8c:	49 89 c3             	mov    r11,rax
   6fc8f:	eb 7b                	jmp    6fd0c <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x19c>
   6fc91:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fc98:	0f 1f 84 00 00 00 00 
   6fc9f:	00 
   6fca0:	4c 89 c9             	mov    rcx,r9
   6fca3:	48 c1 e9 03          	shr    rcx,0x3
   6fca7:	4c 8d 59 09          	lea    r11,[rcx+0x9]
   6fcab:	49 39 f3             	cmp    r11,rsi
   6fcae:	77 dc                	ja     6fc8c <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x11c>
   6fcb0:	49 89 c3             	mov    r11,rax
   6fcb3:	49 c1 eb 03          	shr    r11,0x3
   6fcb7:	4e 8b 1c 1f          	mov    r11,QWORD PTR [rdi+r11*1]
   6fcbb:	31 db                	xor    ebx,ebx
   6fcbd:	f3 49 0f b8 db       	popcnt rbx,r11
   6fcc2:	4c 8b 34 0a          	mov    r14,QWORD PTR [rdx+rcx*1]
   6fcc6:	44 0f b6 7c 0a 08    	movzx  r15d,BYTE PTR [rdx+rcx*1+0x8]
   6fccc:	44 89 c9             	mov    ecx,r9d
   6fccf:	80 e1 07             	and    cl,0x7
   6fcd2:	4d 0f ad fe          	shrd   r14,r15,cl
   6fcd6:	c4 c1 fb 92 ce       	kmovq  k1,r14
   6fcdb:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6fce1:	c4 c1 fb 92 cb       	kmovq  k1,r11
   6fce6:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6fcec:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6fcf2:	62 d1 fe 48 7f 24 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm4
   6fcf9:	49 01 d9             	add    r9,rbx
   6fcfc:	4c 8d 58 40          	lea    r11,[rax+0x40]
   6fd00:	48 83 e8 80          	sub    rax,0xffffffffffffff80
   6fd04:	4c 39 c0             	cmp    rax,r8
   6fd07:	4c 89 d8             	mov    rax,r11
   6fd0a:	76 94                	jbe    6fca0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x130>
   6fd0c:	4c 89 c3             	mov    rbx,r8
   6fd0f:	4c 29 db             	sub    rbx,r11
   6fd12:	0f 86 ef 00 00 00    	jbe    6fe07 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x297>
   6fd18:	41 bf 09 00 00 00    	mov    r15d,0x9
   6fd1e:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   6fd25:	e9 9d 00 00 00       	jmp    6fdc7 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x257>
   6fd2a:	66 0f 1f 44 00 00    	nop    WORD PTR [rax+rax*1+0x0]
   6fd30:	4c 89 d8             	mov    rax,r11
   6fd33:	48 c1 e8 03          	shr    rax,0x3
   6fd37:	48 8b 04 07          	mov    rax,QWORD PTR [rdi+rax*1]
   6fd3b:	c4 e1 fc 46 c8       	kxnorq k1,k0,k0
   6fd40:	4c 89 c9             	mov    rcx,r9
   6fd43:	48 c1 e9 03          	shr    rcx,0x3
   6fd47:	49 89 f5             	mov    r13,rsi
   6fd4a:	49 29 cd             	sub    r13,rcx
   6fd4d:	41 be 00 00 00 00    	mov    r14d,0x0
   6fd53:	4d 0f 42 ee          	cmovb  r13,r14
   6fd57:	49 83 fd 09          	cmp    r13,0x9
   6fd5b:	4d 0f 43 ef          	cmovae r13,r15
   6fd5f:	c4 42 90 f5 ec       	bzhi   r13,r12,r13
   6fd64:	48 39 f1             	cmp    rcx,rsi
   6fd67:	48 0f 43 ce          	cmovae rcx,rsi
   6fd6b:	c4 c1 7b 92 d5       	kmovd  k2,r13d
   6fd70:	62 f1 7f 8a 6f 1c 0a 	vmovdqu8 xmm3{k2}{z},XMMWORD PTR [rdx+rcx*1]
   6fd77:	c4 c1 f9 7e dd       	vmovq  r13,xmm3
   6fd7c:	c4 c3 f9 16 de 01    	vpextrq r14,xmm3,0x1
   6fd82:	44 89 c9             	mov    ecx,r9d
   6fd85:	80 e1 07             	and    cl,0x7
   6fd88:	4d 0f ad f5          	shrd   r13,r14,cl
   6fd8c:	c4 c1 fb 92 d5       	kmovq  k2,r13
   6fd91:	62 f2 75 4a 66 da    	vpblendmb zmm3{k2},zmm1,zmm2
   6fd97:	c4 e1 fb 92 d0       	kmovq  k2,rax
   6fd9c:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6fda2:	62 f2 7d 4a 62 e3    	vpexpandb zmm4{k2},zmm3
   6fda8:	62 91 7f 49 7f 24 1a 	vmovdqu8 ZMMWORD PTR [r10+r11*1]{k1},zmm4
   6fdaf:	f3 48 0f b8 c0       	popcnt rax,rax
   6fdb4:	4c 01 c8             	add    rax,r9
   6fdb7:	49 83 c3 40          	add    r11,0x40
   6fdbb:	48 83 c3 c0          	add    rbx,0xffffffffffffffc0
   6fdbf:	49 89 c1             	mov    r9,rax
   6fdc2:	4d 39 c3             	cmp    r11,r8
   6fdc5:	73 43                	jae    6fe0a <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x29a>
   6fdc7:	48 83 fb 3f          	cmp    rbx,0x3f
   6fdcb:	0f 87 5f ff ff ff    	ja     6fd30 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1c0>
   6fdd1:	48 8d 43 07          	lea    rax,[rbx+0x7]
   6fdd5:	48 c1 e8 03          	shr    rax,0x3
   6fdd9:	c4 c2 f8 f5 c4       	bzhi   rax,r12,rax
   6fdde:	4c 89 d9             	mov    rcx,r11
   6fde1:	48 c1 e9 03          	shr    rcx,0x3
   6fde5:	c5 fb 92 c8          	kmovd  k1,eax
   6fde9:	62 f1 7f 89 6f 1c 0f 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdi+rcx*1]
   6fdf0:	c4 e1 f9 7e d8       	vmovq  rax,xmm3
   6fdf5:	c4 c2 e0 f5 cc       	bzhi   rcx,r12,rbx
   6fdfa:	48 21 c8             	and    rax,rcx
   6fdfd:	c4 e1 fb 92 c9       	kmovq  k1,rcx
   6fe02:	e9 39 ff ff ff       	jmp    6fd40 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x1d0>
   6fe07:	4c 89 c8             	mov    rax,r9
   6fe0a:	5b                   	pop    rbx
   6fe0b:	41 5c                	pop    r12
   6fe0d:	41 5d                	pop    r13
   6fe0f:	41 5e                	pop    r14
   6fe11:	41 5f                	pop    r15
   6fe13:	5d                   	pop    rbp
   6fe14:	c5 f8 77             	vzeroupper
   6fe17:	c3                   	ret
   6fe18:	49 c7 c3 ff ff ff ff 	mov    r11,0xffffffffffffffff
   6fe1f:	e9 6e fd ff ff       	jmp    6fb92 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb0_EB6_+0x22>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:


target/x86-prs/bin/probe-leaf-expand-tail-v66-v4:     file format elf64-x86-64


Disassembly of section .text:

000000000006fe30 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_>:
   6fe30:	55                   	push   rbp
   6fe31:	48 89 e5             	mov    rbp,rsp
   6fe34:	41 57                	push   r15
   6fe36:	41 56                	push   r14
   6fe38:	41 55                	push   r13
   6fe3a:	41 54                	push   r12
   6fe3c:	53                   	push   rbx
   6fe3d:	45 31 db             	xor    r11d,r11d
   6fe40:	48 89 4d d0          	mov    QWORD PTR [rbp-0x30],rcx
   6fe44:	48 89 c8             	mov    rax,rcx
   6fe47:	48 83 e8 08          	sub    rax,0x8
   6fe4b:	4c 0f 43 d8          	cmovae r11,rax
   6fe4f:	4c 89 d8             	mov    rax,r11
   6fe52:	48 c1 e8 3d          	shr    rax,0x3d
   6fe56:	0f 85 9e 02 00 00    	jne    700fa <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2ca>
   6fe5c:	49 c1 e3 03          	shl    r11,0x3
   6fe60:	4c 8b 55 20          	mov    r10,QWORD PTR [rbp+0x20]
   6fe64:	62 d2 7d 48 7a c1    	vpbroadcastb zmm0,r9d
   6fe6a:	62 f2 7d 48 78 4d 10 	vpbroadcastb zmm1,BYTE PTR [rbp+0x10]
   6fe71:	62 f2 7d 48 78 55 18 	vpbroadcastb zmm2,BYTE PTR [rbp+0x18]
   6fe78:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   6fe7f:	73 0a                	jae    6fe8b <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x5b>
   6fe81:	31 c0                	xor    eax,eax
   6fe83:	45 31 c9             	xor    r9d,r9d
   6fe86:	e9 cb 00 00 00       	jmp    6ff56 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x126>
   6fe8b:	31 db                	xor    ebx,ebx
   6fe8d:	31 c0                	xor    eax,eax
   6fe8f:	eb 25                	jmp    6feb6 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x86>
   6fe91:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6fe98:	0f 1f 84 00 00 00 00 
   6fe9f:	00 
   6fea0:	49 89 d9             	mov    r9,rbx
   6fea3:	48 8d 88 00 01 00 00 	lea    rcx,[rax+0x100]
   6feaa:	4c 89 cb             	mov    rbx,r9
   6fead:	4c 39 c1             	cmp    rcx,r8
   6feb0:	0f 87 a0 00 00 00    	ja     6ff56 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x126>
   6feb6:	4c 89 c1             	mov    rcx,r8
   6feb9:	48 29 c1             	sub    rcx,rax
   6febc:	4d 89 d9             	mov    r9,r11
   6febf:	49 29 d9             	sub    r9,rbx
   6fec2:	41 be 00 00 00 00    	mov    r14d,0x0
   6fec8:	4d 0f 43 f1          	cmovae r14,r9
   6fecc:	4c 39 f1             	cmp    rcx,r14
   6fecf:	4c 0f 42 f1          	cmovb  r14,rcx
   6fed3:	49 81 fe ff 00 00 00 	cmp    r14,0xff
   6feda:	76 77                	jbe    6ff53 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x123>
   6fedc:	49 83 e6 c0          	and    r14,0xffffffffffffffc0
   6fee0:	49 01 c6             	add    r14,rax
   6fee3:	4c 39 f0             	cmp    rax,r14
   6fee6:	73 b8                	jae    6fea0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x70>
   6fee8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6feef:	00 
   6fef0:	48 89 c1             	mov    rcx,rax
   6fef3:	48 c1 e9 03          	shr    rcx,0x3
   6fef7:	4c 8b 3c 0f          	mov    r15,QWORD PTR [rdi+rcx*1]
   6fefb:	49 f7 d7             	not    r15
   6fefe:	45 31 c9             	xor    r9d,r9d
   6ff01:	f3 4d 0f b8 cf       	popcnt r9,r15
   6ff06:	89 d9                	mov    ecx,ebx
   6ff08:	49 01 d9             	add    r9,rbx
   6ff0b:	48 c1 eb 03          	shr    rbx,0x3
   6ff0f:	4c 8b 24 1a          	mov    r12,QWORD PTR [rdx+rbx*1]
   6ff13:	0f b6 5c 1a 08       	movzx  ebx,BYTE PTR [rdx+rbx*1+0x8]
   6ff18:	80 e1 07             	and    cl,0x7
   6ff1b:	49 0f ad dc          	shrd   r12,rbx,cl
   6ff1f:	c4 c1 fb 92 cc       	kmovq  k1,r12
   6ff24:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ff2a:	c4 c1 fb 92 cf       	kmovq  k1,r15
   6ff2f:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6ff35:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6ff3b:	62 d1 fe 48 7f 24 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm4
   6ff42:	48 83 c0 40          	add    rax,0x40
   6ff46:	4c 89 cb             	mov    rbx,r9
   6ff49:	4c 39 f0             	cmp    rax,r14
   6ff4c:	72 a2                	jb     6fef0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0xc0>
   6ff4e:	e9 50 ff ff ff       	jmp    6fea3 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x73>
   6ff53:	49 89 d9             	mov    r9,rbx
   6ff56:	48 8d 48 40          	lea    rcx,[rax+0x40]
   6ff5a:	4c 39 c1             	cmp    rcx,r8
   6ff5d:	76 11                	jbe    6ff70 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x140>
   6ff5f:	49 89 c3             	mov    r11,rax
   6ff62:	eb 7c                	jmp    6ffe0 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1b0>
   6ff64:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   6ff6b:	00 00 00 00 00 
   6ff70:	4c 89 c9             	mov    rcx,r9
   6ff73:	48 c1 e9 03          	shr    rcx,0x3
   6ff77:	4c 8d 59 09          	lea    r11,[rcx+0x9]
   6ff7b:	4c 3b 5d d0          	cmp    r11,QWORD PTR [rbp-0x30]
   6ff7f:	77 de                	ja     6ff5f <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x12f>
   6ff81:	49 89 c3             	mov    r11,rax
   6ff84:	49 c1 eb 03          	shr    r11,0x3
   6ff88:	4e 8b 1c 1f          	mov    r11,QWORD PTR [rdi+r11*1]
   6ff8c:	49 f7 d3             	not    r11
   6ff8f:	31 db                	xor    ebx,ebx
   6ff91:	f3 49 0f b8 db       	popcnt rbx,r11
   6ff96:	4c 8b 34 0a          	mov    r14,QWORD PTR [rdx+rcx*1]
   6ff9a:	44 0f b6 7c 0a 08    	movzx  r15d,BYTE PTR [rdx+rcx*1+0x8]
   6ffa0:	44 89 c9             	mov    ecx,r9d
   6ffa3:	80 e1 07             	and    cl,0x7
   6ffa6:	4d 0f ad fe          	shrd   r14,r15,cl
   6ffaa:	c4 c1 fb 92 ce       	kmovq  k1,r14
   6ffaf:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   6ffb5:	c4 c1 fb 92 cb       	kmovq  k1,r11
   6ffba:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   6ffc0:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   6ffc6:	62 d1 fe 48 7f 24 02 	vmovdqu64 ZMMWORD PTR [r10+rax*1],zmm4
   6ffcd:	49 01 d9             	add    r9,rbx
   6ffd0:	4c 8d 58 40          	lea    r11,[rax+0x40]
   6ffd4:	48 83 e8 80          	sub    rax,0xffffffffffffff80
   6ffd8:	4c 39 c0             	cmp    rax,r8
   6ffdb:	4c 89 d8             	mov    rax,r11
   6ffde:	76 90                	jbe    6ff70 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x140>
   6ffe0:	4c 89 c3             	mov    rbx,r8
   6ffe3:	4c 29 db             	sub    rbx,r11
   6ffe6:	0f 86 fd 00 00 00    	jbe    700e9 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2b9>
   6ffec:	49 c7 c4 ff ff ff ff 	mov    r12,0xffffffffffffffff
   6fff3:	e9 b6 00 00 00       	jmp    700ae <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x27e>
   6fff8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   6ffff:	00 
   70000:	4c 89 d8             	mov    rax,r11
   70003:	48 c1 e8 03          	shr    rax,0x3
   70007:	48 8b 0c 07          	mov    rcx,QWORD PTR [rdi+rax*1]
   7000b:	48 c7 c0 ff ff ff ff 	mov    rax,0xffffffffffffffff
   70012:	c4 62 f0 f2 e8       	andn   r13,rcx,rax
   70017:	4c 89 c9             	mov    rcx,r9
   7001a:	48 c1 e9 03          	shr    rcx,0x3
   7001e:	4c 8b 75 d0          	mov    r14,QWORD PTR [rbp-0x30]
   70022:	4c 89 f6             	mov    rsi,r14
   70025:	48 29 ce             	sub    rsi,rcx
   70028:	41 bf 00 00 00 00    	mov    r15d,0x0
   7002e:	49 0f 42 f7          	cmovb  rsi,r15
   70032:	48 83 fe 09          	cmp    rsi,0x9
   70036:	41 bf 09 00 00 00    	mov    r15d,0x9
   7003c:	49 0f 43 f7          	cmovae rsi,r15
   70040:	c4 c2 c8 f5 f4       	bzhi   rsi,r12,rsi
   70045:	4c 39 f1             	cmp    rcx,r14
   70048:	49 0f 43 ce          	cmovae rcx,r14
   7004c:	c5 fb 92 ce          	kmovd  k1,esi
   70050:	62 f1 7f 89 6f 1c 0a 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdx+rcx*1]
   70057:	c4 e1 f9 7e de       	vmovq  rsi,xmm3
   7005c:	c4 c3 f9 16 de 01    	vpextrq r14,xmm3,0x1
   70062:	44 89 c9             	mov    ecx,r9d
   70065:	80 e1 07             	and    cl,0x7
   70068:	4c 0f ad f6          	shrd   rsi,r14,cl
   7006c:	c4 e1 fb 92 ce       	kmovq  k1,rsi
   70071:	c4 e1 fb 92 d0       	kmovq  k2,rax
   70076:	62 f2 75 49 66 da    	vpblendmb zmm3{k1},zmm1,zmm2
   7007c:	c4 c1 fb 92 cd       	kmovq  k1,r13
   70081:	62 f1 fd 48 6f e0    	vmovdqa64 zmm4,zmm0
   70087:	62 f2 7d 49 62 e3    	vpexpandb zmm4{k1},zmm3
   7008d:	62 91 7f 4a 7f 24 1a 	vmovdqu8 ZMMWORD PTR [r10+r11*1]{k2},zmm4
   70094:	31 c0                	xor    eax,eax
   70096:	f3 49 0f b8 c5       	popcnt rax,r13
   7009b:	4c 01 c8             	add    rax,r9
   7009e:	49 83 c3 40          	add    r11,0x40
   700a2:	48 83 c3 c0          	add    rbx,0xffffffffffffffc0
   700a6:	49 89 c1             	mov    r9,rax
   700a9:	4d 39 c3             	cmp    r11,r8
   700ac:	73 3e                	jae    700ec <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x2bc>
   700ae:	48 83 fb 3f          	cmp    rbx,0x3f
   700b2:	0f 87 48 ff ff ff    	ja     70000 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1d0>
   700b8:	48 8d 43 07          	lea    rax,[rbx+0x7]
   700bc:	48 c1 e8 03          	shr    rax,0x3
   700c0:	c4 c2 f8 f5 c4       	bzhi   rax,r12,rax
   700c5:	4c 89 d9             	mov    rcx,r11
   700c8:	48 c1 e9 03          	shr    rcx,0x3
   700cc:	c5 fb 92 c8          	kmovd  k1,eax
   700d0:	62 f1 7f 89 6f 1c 0f 	vmovdqu8 xmm3{k1}{z},XMMWORD PTR [rdi+rcx*1]
   700d7:	c4 e1 f9 7e d9       	vmovq  rcx,xmm3
   700dc:	c4 c2 e0 f5 c4       	bzhi   rax,r12,rbx
   700e1:	48 21 c1             	and    rcx,rax
   700e4:	e9 29 ff ff ff       	jmp    70012 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x1e2>
   700e9:	4c 89 c8             	mov    rax,r9
   700ec:	5b                   	pop    rbx
   700ed:	41 5c                	pop    r12
   700ef:	41 5d                	pop    r13
   700f1:	41 5e                	pop    r14
   700f3:	41 5f                	pop    r15
   700f5:	5d                   	pop    rbp
   700f6:	c5 f8 77             	vzeroupper
   700f9:	c3                   	ret
   700fa:	49 c7 c3 ff ff ff ff 	mov    r11,0xffffffffffffffff
   70101:	e9 5a fd ff ff       	jmp    6fe60 <_RINvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51223merge_cst_cstcst_avx512Kb1_EB6_+0x30>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
