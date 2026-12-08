
target/x86-prs/bin/probe-expand-or-v52-v4:     file format elf64-x86-64


Disassembly of section .text:

0000000000075d70 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512>:
   75d70:	55                   	push   rbp
   75d71:	48 89 e5             	mov    rbp,rsp
   75d74:	41 57                	push   r15
   75d76:	41 56                	push   r14
   75d78:	41 55                	push   r13
   75d7a:	41 54                	push   r12
   75d7c:	53                   	push   rbx
   75d7d:	4c 8b 6d 18          	mov    r13,QWORD PTR [rbp+0x18]
   75d81:	48 8b 75 10          	mov    rsi,QWORD PTR [rbp+0x10]
   75d85:	48 81 fa 00 02 00 00 	cmp    rdx,0x200
   75d8c:	0f 83 a4 02 00 00    	jae    76036 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x2c6>
   75d92:	45 31 f6             	xor    r14d,r14d
   75d95:	31 c0                	xor    eax,eax
   75d97:	4d 8d 96 80 00 00 00 	lea    r10,[r14+0x80]
   75d9e:	49 39 d2             	cmp    r10,rdx
   75da1:	76 0d                	jbe    75db0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x40>
   75da3:	4d 89 f4             	mov    r12,r14
   75da6:	49 89 c3             	mov    r11,rax
   75da9:	e9 c1 00 00 00       	jmp    75e6f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0xff>
   75dae:	66 90                	xchg   ax,ax
   75db0:	4c 8d 90 80 00 00 00 	lea    r10,[rax+0x80]
   75db7:	49 39 f2             	cmp    r10,rsi
   75dba:	77 e7                	ja     75da3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x33>
   75dbc:	4d 89 f2             	mov    r10,r14
   75dbf:	49 29 c2             	sub    r10,rax
   75dc2:	49 83 ea 80          	sub    r10,0xffffffffffffff80
   75dc6:	4d 39 c2             	cmp    r10,r8
   75dc9:	77 d8                	ja     75da3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x33>
   75dcb:	4d 89 f2             	mov    r10,r14
   75dce:	49 c1 ea 03          	shr    r10,0x3
   75dd2:	4e 8b 14 17          	mov    r10,QWORD PTR [rdi+r10*1]
   75dd6:	4d 8d 5e 40          	lea    r11,[r14+0x40]
   75dda:	49 c1 eb 03          	shr    r11,0x3
   75dde:	4e 8b 1c 1f          	mov    r11,QWORD PTR [rdi+r11*1]
   75de2:	31 db                	xor    ebx,ebx
   75de4:	f3 49 0f b8 da       	popcnt rbx,r10
   75de9:	c4 c1 fb 92 ca       	kmovq  k1,r10
   75dee:	49 89 ca             	mov    r10,rcx
   75df1:	49 29 c2             	sub    r10,rax
   75df4:	c4 e1 f8 44 d1       	knotq  k2,k1
   75df9:	62 92 7d ca 62 04 32 	vpexpandb zmm0{k2}{z},ZMMWORD PTR [r10+r14*1]
   75e00:	4d 8d 14 01          	lea    r10,[r9+rax*1]
   75e04:	c4 c1 fb 92 d3       	kmovq  k2,r11
   75e09:	62 b2 7d ca 62 0c 13 	vpexpandb zmm1{k2}{z},ZMMWORD PTR [rbx+r10*1]
   75e10:	f3 4d 0f b8 db       	popcnt r11,r11
   75e15:	4c 8d 14 03          	lea    r10,[rbx+rax*1]
   75e19:	62 d2 7d c9 62 14 01 	vpexpandb zmm2{k1}{z},ZMMWORD PTR [r9+rax*1]
   75e20:	48 89 c8             	mov    rax,rcx
   75e23:	4c 29 d0             	sub    rax,r10
   75e26:	62 f1 ed 48 eb c0    	vporq  zmm0,zmm2,zmm0
   75e2c:	c4 e1 f8 44 ca       	knotq  k1,k2
   75e31:	62 b2 7d c9 62 54 30 	vpexpandb zmm2{k1}{z},ZMMWORD PTR [rax+r14*1+0x40]
   75e38:	40 
   75e39:	62 f1 f5 48 eb ca    	vporq  zmm1,zmm1,zmm2
   75e3f:	62 91 fe 48 7f 44 35 	vmovdqu64 ZMMWORD PTR [r13+r14*1+0x0],zmm0
   75e46:	00 
   75e47:	62 91 fe 48 7f 4c 35 	vmovdqu64 ZMMWORD PTR [r13+r14*1+0x40],zmm1
   75e4e:	01 
   75e4f:	4d 01 d3             	add    r11,r10
   75e52:	4d 8d a6 80 00 00 00 	lea    r12,[r14+0x80]
   75e59:	49 81 c6 00 01 00 00 	add    r14,0x100
   75e60:	4c 89 d8             	mov    rax,r11
   75e63:	49 39 d6             	cmp    r14,rdx
   75e66:	4d 89 e6             	mov    r14,r12
   75e69:	0f 86 41 ff ff ff    	jbe    75db0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x40>
   75e6f:	49 8d 44 24 40       	lea    rax,[r12+0x40]
   75e74:	48 39 d0             	cmp    rax,rdx
   75e77:	77 6e                	ja     75ee7 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x177>
   75e79:	0f 1f 80 00 00 00 00 	nop    DWORD PTR [rax+0x0]
   75e80:	4c 8d 60 c0          	lea    r12,[rax-0x40]
   75e84:	4d 8d 53 40          	lea    r10,[r11+0x40]
   75e88:	49 39 f2             	cmp    r10,rsi
   75e8b:	77 5a                	ja     75ee7 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x177>
   75e8d:	49 89 c2             	mov    r10,rax
   75e90:	4d 29 da             	sub    r10,r11
   75e93:	4d 39 c2             	cmp    r10,r8
   75e96:	77 4f                	ja     75ee7 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x177>
   75e98:	49 c1 ec 03          	shr    r12,0x3
   75e9c:	4e 8b 14 27          	mov    r10,QWORD PTR [rdi+r12*1]
   75ea0:	31 db                	xor    ebx,ebx
   75ea2:	f3 49 0f b8 da       	popcnt rbx,r10
   75ea7:	c4 c1 fb 92 ca       	kmovq  k1,r10
   75eac:	49 89 ca             	mov    r10,rcx
   75eaf:	4d 29 da             	sub    r10,r11
   75eb2:	c4 e1 f8 44 d1       	knotq  k2,k1
   75eb7:	62 d2 7d ca 62 44 02 	vpexpandb zmm0{k2}{z},ZMMWORD PTR [r10+rax*1-0x40]
   75ebe:	c0 
   75ebf:	62 92 7d c9 62 0c 19 	vpexpandb zmm1{k1}{z},ZMMWORD PTR [r9+r11*1]
   75ec6:	62 f1 f5 48 eb c0    	vporq  zmm0,zmm1,zmm0
   75ecc:	62 d1 fe 48 7f 44 05 	vmovdqu64 ZMMWORD PTR [r13+rax*1-0x40],zmm0
   75ed3:	ff 
   75ed4:	49 01 db             	add    r11,rbx
   75ed7:	48 83 c0 40          	add    rax,0x40
   75edb:	48 39 d0             	cmp    rax,rdx
   75ede:	76 a0                	jbe    75e80 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x110>
   75ee0:	48 83 c0 c0          	add    rax,0xffffffffffffffc0
   75ee4:	49 89 c4             	mov    r12,rax
   75ee7:	49 89 d6             	mov    r14,rdx
   75eea:	4d 29 e6             	sub    r14,r12
   75eed:	0f 86 50 02 00 00    	jbe    76143 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x3d3>
   75ef3:	4c 89 45 b8          	mov    QWORD PTR [rbp-0x48],r8
   75ef7:	48 89 55 c0          	mov    QWORD PTR [rbp-0x40],rdx
   75efb:	4c 89 4d c8          	mov    QWORD PTR [rbp-0x38],r9
   75eff:	48 c7 c2 ff ff ff ff 	mov    rdx,0xffffffffffffffff
   75f06:	48 89 4d d0          	mov    QWORD PTR [rbp-0x30],rcx
   75f0a:	e9 ec 00 00 00       	jmp    75ffb <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x28b>
   75f0f:	90                   	nop
   75f10:	4c 89 e0             	mov    rax,r12
   75f13:	48 c1 e8 03          	shr    rax,0x3
   75f17:	4c 8b 14 07          	mov    r10,QWORD PTR [rdi+rax*1]
   75f1b:	49 c7 c5 ff ff ff ff 	mov    r13,0xffffffffffffffff
   75f22:	49 c7 c1 ff ff ff ff 	mov    r9,0xffffffffffffffff
   75f29:	31 c0                	xor    eax,eax
   75f2b:	f3 49 0f b8 c2       	popcnt rax,r10
   75f30:	45 31 ff             	xor    r15d,r15d
   75f33:	f3 4d 0f b8 fd       	popcnt r15,r13
   75f38:	49 29 c7             	sub    r15,rax
   75f3b:	4c 89 e3             	mov    rbx,r12
   75f3e:	4c 29 db             	sub    rbx,r11
   75f41:	48 8b 55 b8          	mov    rdx,QWORD PTR [rbp-0x48]
   75f45:	49 89 d0             	mov    r8,rdx
   75f48:	49 29 d8             	sub    r8,rbx
   75f4b:	b9 00 00 00 00       	mov    ecx,0x0
   75f50:	4c 0f 42 c1          	cmovb  r8,rcx
   75f54:	4d 39 f8             	cmp    r8,r15
   75f57:	4d 0f 43 c7          	cmovae r8,r15
   75f5b:	48 8b 75 10          	mov    rsi,QWORD PTR [rbp+0x10]
   75f5f:	49 89 f7             	mov    r15,rsi
   75f62:	4d 29 df             	sub    r15,r11
   75f65:	4c 0f 42 f9          	cmovb  r15,rcx
   75f69:	49 39 c7             	cmp    r15,rax
   75f6c:	4c 0f 43 f8          	cmovae r15,rax
   75f70:	45 89 c0             	mov    r8d,r8d
   75f73:	c4 42 b8 f5 c1       	bzhi   r8,r9,r8
   75f78:	c4 c1 fb 92 c8       	kmovq  k1,r8
   75f7d:	48 39 d3             	cmp    rbx,rdx
   75f80:	48 0f 43 da          	cmovae rbx,rdx
   75f84:	48 8b 4d d0          	mov    rcx,QWORD PTR [rbp-0x30]
   75f88:	62 f1 7f c9 6f 04 19 	vmovdqu8 zmm0{k1}{z},ZMMWORD PTR [rcx+rbx*1]
   75f8f:	c4 42 80 f5 c1       	bzhi   r8,r9,r15
   75f94:	49 39 f3             	cmp    r11,rsi
   75f97:	c4 c1 fb 92 c8       	kmovq  k1,r8
   75f9c:	49 0f 42 f3          	cmovb  rsi,r11
   75fa0:	48 8b 55 c8          	mov    rdx,QWORD PTR [rbp-0x38]
   75fa4:	62 f1 7f c9 6f 0c 32 	vmovdqu8 zmm1{k1}{z},ZMMWORD PTR [rdx+rsi*1]
   75fab:	c4 42 a8 f2 c5       	andn   r8,r10,r13
   75fb0:	c4 c1 fb 92 c8       	kmovq  k1,r8
   75fb5:	c4 c1 fb 92 d2       	kmovq  k2,r10
   75fba:	c4 c1 fb 92 dd       	kmovq  k3,r13
   75fbf:	62 f2 7d c9 62 c0    	vpexpandb zmm0{k1}{z},zmm0
   75fc5:	62 f2 7d ca 62 c9    	vpexpandb zmm1{k2}{z},zmm1
   75fcb:	62 f1 f5 48 eb c0    	vporq  zmm0,zmm1,zmm0
   75fd1:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   75fd5:	62 b1 7f 4b 7f 04 22 	vmovdqu8 ZMMWORD PTR [rdx+r12*1]{k3},zmm0
   75fdc:	4c 01 d8             	add    rax,r11
   75fdf:	49 83 c4 40          	add    r12,0x40
   75fe3:	49 83 c6 c0          	add    r14,0xffffffffffffffc0
   75fe7:	49 89 c3             	mov    r11,rax
   75fea:	4c 3b 65 c0          	cmp    r12,QWORD PTR [rbp-0x40]
   75fee:	48 c7 c2 ff ff ff ff 	mov    rdx,0xffffffffffffffff
   75ff5:	0f 83 4b 01 00 00    	jae    76146 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x3d6>
   75ffb:	49 83 fe 3f          	cmp    r14,0x3f
   75fff:	0f 87 0b ff ff ff    	ja     75f10 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x1a0>
   76005:	49 8d 46 07          	lea    rax,[r14+0x7]
   76009:	48 c1 e8 03          	shr    rax,0x3
   7600d:	c4 e2 f8 f5 c2       	bzhi   rax,rdx,rax
   76012:	4d 89 e2             	mov    r10,r12
   76015:	49 c1 ea 03          	shr    r10,0x3
   76019:	c5 fb 92 c8          	kmovd  k1,eax
   7601d:	62 b1 7f 89 6f 04 17 	vmovdqu8 xmm0{k1}{z},XMMWORD PTR [rdi+r10*1]
   76024:	c4 c1 f9 7e c2       	vmovq  r10,xmm0
   76029:	c4 62 88 f5 ea       	bzhi   r13,rdx,r14
   7602e:	4d 21 ea             	and    r10,r13
   76031:	e9 ec fe ff ff       	jmp    75f22 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x1b2>
   76036:	31 c0                	xor    eax,eax
   76038:	45 31 f6             	xor    r14d,r14d
   7603b:	eb 17                	jmp    76054 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x2e4>
   7603d:	0f 1f 00             	nop    DWORD PTR [rax]
   76040:	49 83 c6 c0          	add    r14,0xffffffffffffffc0
   76044:	4d 8d 96 00 02 00 00 	lea    r10,[r14+0x200]
   7604b:	49 39 d2             	cmp    r10,rdx
   7604e:	0f 87 43 fd ff ff    	ja     75d97 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x27>
   76054:	49 89 d2             	mov    r10,rdx
   76057:	4d 29 f2             	sub    r10,r14
   7605a:	4a 8d 1c 00          	lea    rbx,[rax+r8*1]
   7605e:	4c 29 f3             	sub    rbx,r14
   76061:	49 39 da             	cmp    r10,rbx
   76064:	49 0f 42 da          	cmovb  rbx,r10
   76068:	49 89 f3             	mov    r11,rsi
   7606b:	49 29 c3             	sub    r11,rax
   7606e:	4c 39 db             	cmp    rbx,r11
   76071:	4c 0f 42 db          	cmovb  r11,rbx
   76075:	49 81 fb ff 01 00 00 	cmp    r11,0x1ff
   7607c:	0f 86 15 fd ff ff    	jbe    75d97 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x27>
   76082:	49 83 e3 80          	and    r11,0xffffffffffffff80
   76086:	4d 01 f3             	add    r11,r14
   76089:	4d 39 de             	cmp    r14,r11
   7608c:	73 b6                	jae    76044 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x2d4>
   7608e:	49 83 c6 40          	add    r14,0x40
   76092:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   76099:	1f 84 00 00 00 00 00 
   760a0:	4d 89 f2             	mov    r10,r14
   760a3:	49 8d 5e c0          	lea    rbx,[r14-0x40]
   760a7:	48 c1 eb 03          	shr    rbx,0x3
   760ab:	48 8b 1c 1f          	mov    rbx,QWORD PTR [rdi+rbx*1]
   760af:	49 c1 ee 03          	shr    r14,0x3
   760b3:	4e 8b 34 37          	mov    r14,QWORD PTR [rdi+r14*1]
   760b7:	45 31 ff             	xor    r15d,r15d
   760ba:	f3 4c 0f b8 fb       	popcnt r15,rbx
   760bf:	c4 e1 fb 92 cb       	kmovq  k1,rbx
   760c4:	48 89 cb             	mov    rbx,rcx
   760c7:	48 29 c3             	sub    rbx,rax
   760ca:	c4 e1 f8 44 d1       	knotq  k2,k1
   760cf:	62 b2 7d ca 62 44 13 	vpexpandb zmm0{k2}{z},ZMMWORD PTR [rbx+r10*1-0x40]
   760d6:	c0 
   760d7:	49 8d 1c 01          	lea    rbx,[r9+rax*1]
   760db:	c4 c1 fb 92 d6       	kmovq  k2,r14
   760e0:	62 d2 7d ca 62 0c 1f 	vpexpandb zmm1{k2}{z},ZMMWORD PTR [r15+rbx*1]
   760e7:	49 8d 1c 07          	lea    rbx,[r15+rax*1]
   760eb:	62 d2 7d c9 62 14 01 	vpexpandb zmm2{k1}{z},ZMMWORD PTR [r9+rax*1]
   760f2:	48 89 c8             	mov    rax,rcx
   760f5:	48 29 d8             	sub    rax,rbx
   760f8:	c4 e1 f8 44 ca       	knotq  k1,k2
   760fd:	62 b2 7d c9 62 1c 10 	vpexpandb zmm3{k1}{z},ZMMWORD PTR [rax+r10*1]
   76104:	31 c0                	xor    eax,eax
   76106:	f3 49 0f b8 c6       	popcnt rax,r14
   7610b:	62 f1 ed 48 eb c0    	vporq  zmm0,zmm2,zmm0
   76111:	62 f1 f5 48 eb cb    	vporq  zmm1,zmm1,zmm3
   76117:	62 91 fe 48 7f 44 15 	vmovdqu64 ZMMWORD PTR [r13+r10*1-0x40],zmm0
   7611e:	ff 
   7611f:	62 91 fe 48 7f 4c 15 	vmovdqu64 ZMMWORD PTR [r13+r10*1+0x0],zmm1
   76126:	00 
   76127:	48 01 d8             	add    rax,rbx
   7612a:	4d 8d b2 80 00 00 00 	lea    r14,[r10+0x80]
   76131:	49 83 c2 40          	add    r10,0x40
   76135:	4d 39 da             	cmp    r10,r11
   76138:	0f 82 62 ff ff ff    	jb     760a0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x330>
   7613e:	e9 fd fe ff ff       	jmp    76040 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd7x86_51220merge_vec_vec_avx512+0x2d0>
   76143:	4c 89 d8             	mov    rax,r11
   76146:	5b                   	pop    rbx
   76147:	41 5c                	pop    r12
   76149:	41 5d                	pop    r13
   7614b:	41 5e                	pop    r14
   7614d:	41 5f                	pop    r15
   7614f:	5d                   	pop    rbp
   76150:	c5 f8 77             	vzeroupper
   76153:	c3                   	ret

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
